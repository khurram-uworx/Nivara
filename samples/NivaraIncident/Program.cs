using Nivara;
using Nivara.Diagnostics;
using Nivara.Expressions;
using Nivara.Samples;
using Nivara.Samples.Incident;
using NivaraIncident;
using System.Diagnostics;

var mode = args.Length > 0 ? args[0] : "";
string datasetPath = SampleArgs.Get(args, "--dataset") ?? "./samples/data/benchmark-1m";
string scenarioId = SampleArgs.Get(args, "--scenario") ?? "A";
int scale = SampleArgs.GetInt(args, "--scale", 1);
long records = SampleArgs.GetLong(args, "--records", 0);
int chunkSize = SampleArgs.GetInt(args, "--chunk-size", 100_000);
int iterations = SampleArgs.GetInt(args, "--iterations", 5);
bool stream = SampleArgs.HasFlag(args, "--stream");
bool benchmark = SampleArgs.HasFlag(args, "--benchmark");
if (SampleArgs.HasFlag(args, "--quick")) { benchmark = true; iterations = 1; }
bool silk = SampleArgs.HasFlag(args, "--silk");
bool gpuForce = SampleArgs.HasFlag(args, "--gpu-force");
string silkPolicy = SampleArgs.Get(args, "--silk-policy") ?? "force";
int minPeriods = SampleArgs.GetInt(args, "--min-periods", 0);
bool openBlas = SampleArgs.HasFlag(args, "--openblas");
bool clblast = SampleArgs.HasFlag(args, "--clblast");
bool compare = SampleArgs.HasFlag(args, "--compare");
int blasThreads = 1;
bool blasThreadsSet = false;
int openBlasThreads = 1;
bool openBlasThreadsSet = false;
for (int i = 1; i < args.Length; i++)
{
    string token = args[i];
    if (Is(token, "--threads"))
    {
        if (i + 1 >= args.Length)
        {
            Console.Error.WriteLine("--threads needs a value.");
            return 1;
        }
        if (!int.TryParse(args[i + 1], out blasThreads) || blasThreads < 1)
        {
            Console.Error.WriteLine($"--threads expects a positive integer; got '{args[i + 1]}'.");
            return 1;
        }
        blasThreadsSet = true;
        i++;
    }
    else if (Is(token, "--openblas-threads"))
    {
        if (i + 1 >= args.Length)
        {
            Console.Error.WriteLine("--openblas-threads needs a value.");
            return 1;
        }
        if (!int.TryParse(args[i + 1], out openBlasThreads) || openBlasThreads < 1)
        {
            Console.Error.WriteLine($"--openblas-threads expects a positive integer; got '{args[i + 1]}'.");
            return 1;
        }
        openBlasThreadsSet = true;
        i++;
    }
    else if (IsValueFlag(token))
    {
        if (i + 1 < args.Length)
            i++;
    }
    else if (IsBoolFlag(token))
        continue;
    else if (token.StartsWith('-'))
    {
        Console.Error.WriteLine($"Unknown option '{token}'.");
        return 1;
    }
}

var scenarioIds = scenarioId.Equals("all", StringComparison.OrdinalIgnoreCase)
    ? new[] { "A", "B", "C", "D" }
    : new[] { scenarioId };

if (blasThreadsSet && !openBlas)
{
    Console.Error.WriteLine("--threads is an option of '--openblas' only; add --openblas or drop --threads.");
    return 1;
}

if (openBlasThreadsSet && !openBlas)
{
    Console.Error.WriteLine("--openblas-threads is an option of '--openblas' only; add --openblas or drop --openblas-threads.");
    return 1;
}

if (clblast && openBlas)
{
    Console.Error.WriteLine("--clblast and --openblas cannot be combined. There is no preference switch.");
    return 1;
}

bool compareAnalyze = compare && mode == "analyze" && benchmark;
if (clblast && mode != "streamix" && !compareAnalyze)
{
    Console.Error.WriteLine("--clblast is valid on streamix, or on analyze --benchmark --compare.");
    return 1;
}

if (compare && mode != "streamix" && !compareAnalyze)
{
    Console.Error.WriteLine("--compare is valid on streamix, or on analyze --benchmark.");
    return 1;
}

if (openBlas && mode != "streamix")
{
    Console.Error.WriteLine("--openblas is valid on streamix only. analyze --benchmark --compare runs that pass itself.");
    return 1;
}

if (!silkPolicy.Equals("force", StringComparison.OrdinalIgnoreCase) && !silkPolicy.Equals("auto", StringComparison.OrdinalIgnoreCase))
{
    Console.Error.WriteLine($"--silk-policy expects 'force' or 'auto'; got '{silkPolicy}'.");
    return 1;
}

if (minPeriods < 0)
{
    Console.Error.WriteLine($"--min-periods expects a non-negative integer; got '{minPeriods}'.");
    return 1;
}

if ((gpuForce || !silkPolicy.Equals("force", StringComparison.OrdinalIgnoreCase)) && !silk)
{
    Console.Error.WriteLine("--gpu-force/--silk-policy are options of '--silk' only; add --silk or drop them.");
    return 1;
}

bool silkForce = gpuForce || silkPolicy.Equals("force", StringComparison.OrdinalIgnoreCase);

switch (mode)
{
    case "generate":
        foreach (var sid in scenarioIds)
            Generate(datasetPath, sid, scale, records);
        break;
    case "analyze":
        if (compare)
        {
            foreach (var sid in scenarioIds)
            {
                if (await CompareAnalyses(datasetPath, Scenarios.Get(sid), iterations, minPeriods) != 0)
                    return 1;
            }
        }
        else
        {
            foreach (var sid in scenarioIds)
                await Analyze(datasetPath, Scenarios.Get(sid), stream, chunkSize, benchmark, iterations, silk, silkForce, minPeriods, gpuForce);
        }
        break;
    case "bench-stream":
        foreach (var sid in scenarioIds)
            BenchStream(datasetPath, Scenarios.Get(sid));
        break;
    case "bench-kernels":
        foreach (var sid in scenarioIds)
            BenchKernels(datasetPath, Scenarios.Get(sid));
        break;
    case "textbook":
        if (silk || stream || compare || openBlas || clblast)
        {
            Console.Error.WriteLine("textbook does not take --silk, --stream, --compare, --openblas, or --clblast.");
            return 1;
        }

        if (SampleArgs.HasFlag(args, "--check"))
        {
            var failures = TextbookKernels.Check();
            if (failures.Count == 0)
            {
                Console.WriteLine("textbook --check: ok");
                break;
            }

            foreach (string failure in failures)
                Console.Error.WriteLine(failure);
            return 1;
        }

        foreach (var sid in scenarioIds)
        {
            if (await TextbookBenchmark.RunAsync(datasetPath, Scenarios.Get(sid), iterations) != 0)
                return 1;
        }

        break;
    case "replay":
        foreach (var sid in scenarioIds)
            await Replay(datasetPath, Scenarios.Get(sid), chunkSize);
        break;
    case "streamix":
        if (compare)
        {
            foreach (var sid in scenarioIds)
            {
                if (await CompareOnline(datasetPath, Scenarios.Get(sid), chunkSize, blasThreads, openBlasThreads) != 0)
                    return 1;
            }
        }
        else
        {
            if (openBlas && !EnableOpenBlas(blasThreads, openBlasThreads))
                return 1;
            Nivara.Extensions.Blas.ClBlastDeviceBlas? device = null;
            if (clblast)
            {
                device = Nivara.Extensions.Blas.NivaraBlas.UseClBlast();
                if (device is null)
                {
                    Console.Error.WriteLine($"CLBlast: requested via --clblast but the session could not be opened: {Nivara.Extensions.Blas.NivaraBlas.LastDiagnostic ?? "unknown reason"}");
                    return 1;
                }
                Console.WriteLine($"CLBlast: enabled ({device.DeviceName}). Explicit device step; no host fallback.");
            }
            try
            {
                foreach (var sid in scenarioIds)
                    await RunStreamixScenarios(datasetPath, Scenarios.Get(sid), chunkSize, device);
            }
            finally
            {
                device?.Dispose();
            }
        }
        break;
    default:
        PrintUsage();
        break;
}

return 0;

void Generate(string dsPath, string sid, int sc, long rec)
{
    if (rec > 0)
        Console.WriteLine($"Generating dataset for scenario {sid} ({rec:N0} records)...");
    else
        Console.WriteLine($"Generating dataset for scenario {sid} (scale {sc})...");

    var sw = Stopwatch.StartNew();
    if (rec > 0)
        DatasetGenerator.GenerateFromRecordCount(dsPath, sid, rec);
    else
        DatasetGenerator.Generate(dsPath, sid, sc);
    sw.Stop();
    Console.WriteLine($"Done in {sw.Elapsed.TotalSeconds:F1}s");
    Console.WriteLine($"Output: {dsPath}");
}

async Task Analyze(string dsPath, IncidentScenario sc, bool doStream, int cs, bool doBenchmark, int iters, bool silk = false, bool gpuForce = true, int minPeriods = 0, bool gpuForceFlag = false, string? forceLabel = null)
{
    string silkForceLabel = forceLabel ?? (gpuForceFlag ? "forced (--gpu-force)" : "forced (--silk-policy force)");
    Console.WriteLine($"Scenario: {sc.Id} - {sc.Name}");
    Console.WriteLine($"Dataset: {dsPath}");
    if (silk)
    {
        Console.WriteLine($"Silk acceleration (--silk): explicit opt-in, fail-loud (no CPU fallback). Policy={silkPolicy.ToLowerInvariant()} (grouped-aggregation offload decision) minPeriods={(minPeriods <= 0 ? "default" : minPeriods.ToString())}.");
        Console.WriteLine("  Silk-backed: Degradation Ordering (RollingMean), Saturation Ordering (RollingMax, per-service composition), Grouped Aggregation (GroupedHashReduce), Grouped MultiStat (GroupedMultiStatReduce).");
        Console.WriteLine("  CPU-only (no Silk kernel / N/A): Deployment Correlation, Regional Partitioning, Typed LINQ Grouped Aggregation.");
        Console.WriteLine("  Library knobs also available (not a named Incident scenario): SilkAnalytics.RollingMin.");
    }
    Console.WriteLine();

    if (doBenchmark)
    {
        Console.WriteLine($"=== Benchmark: Nivara ({iters} iterations, median) ===");
        Console.WriteLine();

        int warmup = 1;
        int totalRuns = warmup + iters;

        // Analysis A: returns QueryFrame - full diagnostics available
        var degradationTimes = new double[iters];
        long degradationRows = 0;
        for (int run = 0; run < totalRuns; run++)
        {
            GC.Collect(2, GCCollectionMode.Forced, true);
            var memBefore = GC.GetTotalMemory(true);
            var iterSw = Stopwatch.StartNew();
            if (silk)
            {
                using var frame = Analysis.AnalyzeDegradationOrderingSilk(dsPath, sc, minPeriods);
                iterSw.Stop();
                var memAfter = GC.GetTotalMemory(false);
                degradationRows = frame.RowCount;
                if (run >= warmup)
                {
                    degradationTimes[run - warmup] = iterSw.Elapsed.TotalMilliseconds;
                    if (run == warmup)
                    {
                        Console.WriteLine($"  Degradation Ordering (Silk RollingMean):");
                        Console.WriteLine($"    Rows: {frame.RowCount:N0} returned");
                        Console.WriteLine($"    GC peak: {(memAfter - memBefore) / 1024.0 / 1024.0:F2} MB");
                    }
                }
            }
            else
            {
                using var qf = Analysis.AnalyzeDegradationOrdering(dsPath, sc);
                using var frame = qf.Collect();
                iterSw.Stop();
                var memAfter = GC.GetTotalMemory(false);
                degradationRows = frame.RowCount;

                if (run >= warmup)
                {
                    degradationTimes[run - warmup] = iterSw.Elapsed.TotalMilliseconds;
                    var diag = qf.GetExecutionDiagnostics();
                    if (run == warmup)
                    {
                        Console.WriteLine($"  Degradation Ordering:");
                        Console.WriteLine($"    Rows: {frame.RowCount:N0} returned");
                        if (diag != null)
                        {
                            Console.WriteLine($"    Diagnostics: {diag.RowsRead:N0} read, {diag.MaterializedColumns} cols, {diag.TotalExecutionTime.TotalMilliseconds:F1}ms exec, {diag.MemoryAllocated / 1024.0 / 1024.0:F2} MB allocated");
                            if (!string.IsNullOrEmpty(diag.PhaseLine))
                                Console.WriteLine($"    phases: {diag.PhaseLine}");
                        }
                        Console.WriteLine($"    GC peak: {(memAfter - memBefore) / 1024.0 / 1024.0:F2} MB");
                    }
                }
            }
        }
        Console.WriteLine($"    Median: {Median(degradationTimes):F1} ms  ({degradationRows:N0} rows)");
        Console.WriteLine();

        // Analyses B-E: return NivaraFrame - report elapsed/rows only
        RunBenchmarkIteration("Deployment Correlation", iters, warmup,
            () => Analysis.AnalyzeDeploymentCorrelation(dsPath, sc));

        RunBenchmarkIteration(silk ? "Saturation Ordering (Silk RollingMax)" : "Saturation Ordering", iters, warmup,
            () => silk ? Analysis.AnalyzeSaturationOrderingSilk(dsPath, sc, minPeriods) : Analysis.AnalyzeSaturationOrdering(dsPath, sc));

        RunBenchmarkIteration("Regional Partitioning", iters, warmup,
            () => Analysis.AnalyzeRegionalPartitioning(dsPath, sc));

        RunBenchmarkIteration(silk ? "Grouped Agg (Silk)" : "Grouped Aggregation", iters, warmup,
            () => Analysis.AnalyzeGroupedAggregation(dsPath, sc, silk, gpuForce, silkForceLabel));

        if (silk)
        {
            RunBenchmarkIteration("Grouped MultiStat (Silk)", iters, warmup,
                () => Analysis.AnalyzeGroupedAggregationMultiStatSilk(dsPath, sc));
        }

        RunBenchmarkIteration("Typed LINQ Grouped Agg", iters, warmup,
            () => Analysis.AnalyzeGroupedAggregationWithTypedLinq(dsPath, sc));

        if (silk)
        {
            var benchDecision = Analysis.LastGpuOffloadDecision;
            if (benchDecision != null)
                Console.WriteLine($"  Silk decision (Grouped Agg): offloaded={benchDecision.Offloaded} reason={benchDecision.Reason} {FormatDecisionTimes(benchDecision)} transfer={benchDecision.TransferBytes} bytes");
            Console.WriteLine($"  Silk kernel (last submit, excludes scan/sort/collect): {Analysis.LastSilkKernelMilliseconds:F1} ms");
            Console.WriteLine("  Silk N/A (no kernel): Deployment Correlation, Regional Partitioning, Typed LINQ Grouped Aggregation.");
        }

        return;
    }

    var sw = Stopwatch.StartNew();

    Console.WriteLine("=== Degradation Ordering ===");
    if (silk)
    {
        using var frame = Analysis.AnalyzeDegradationOrderingSilk(dsPath, sc, minPeriods);
        PrintFrameSummary(frame);
        Console.WriteLine("  (Silk: SilkAnalytics.RollingMean, F32, fail-loud)");
    }
    else
    {
        using var degradationQf = Analysis.AnalyzeDegradationOrdering(dsPath, sc);
        if (doStream)
        {
            int rowCount = 0;
            await foreach (var chunk in degradationQf.AsStream(cs))
            {
                using (chunk)
                {
                    rowCount += chunk.RowCount;
                    PrintFrameSummary(chunk);
                }
            }
            Console.WriteLine($"  Total rows streamed: {rowCount}");
        }
        else
        {
            using var collected = degradationQf.Collect();
            PrintFrameSummary(collected);
        }
    }

    Console.WriteLine();
    Console.WriteLine("=== Deployment Correlation ===");
    PrintFrameSummary(Analysis.AnalyzeDeploymentCorrelation(dsPath, sc));
    if (silk)
        Console.WriteLine("  (Silk N/A: no SilkAnalytics kernel; CPU reference path)");

    Console.WriteLine();
    Console.WriteLine("=== Saturation Ordering ===");
    if (silk)
    {
        PrintFrameSummary(Analysis.AnalyzeSaturationOrderingSilk(dsPath, sc, minPeriods));
        Console.WriteLine("  (Silk: SilkAnalytics.RollingMax per service partition, F32, fail-loud)");
    }
    else
    {
        PrintFrameSummary(Analysis.AnalyzeSaturationOrdering(dsPath, sc));
    }

    Console.WriteLine();
    Console.WriteLine("=== Regional Partitioning ===");
    PrintFrameSummary(Analysis.AnalyzeRegionalPartitioning(dsPath, sc));
    if (silk)
        Console.WriteLine("  (Silk N/A: no SilkAnalytics kernel; CPU reference path)");

    Console.WriteLine();
    Console.WriteLine("=== Grouped Aggregation ===");
    PrintFrameSummary(Analysis.AnalyzeGroupedAggregation(dsPath, sc, silk, gpuForce, silkForceLabel));
    var groupedDecision = Analysis.LastGpuOffloadDecision;
    if (groupedDecision != null)
        Console.WriteLine($"  GPU decision: offloaded={groupedDecision.Offloaded} reason={groupedDecision.Reason} {FormatDecisionTimes(groupedDecision)} transfer={groupedDecision.TransferBytes} bytes");
    if (silk)
        Console.WriteLine($"  Silk kernel (last submit, excludes scan/sort/collect): {Analysis.LastSilkKernelMilliseconds:F1} ms");

    if (silk)
    {
        Console.WriteLine();
        Console.WriteLine("=== Grouped MultiStat (Silk) ===");
        PrintFrameSummary(Analysis.AnalyzeGroupedAggregationMultiStatSilk(dsPath, sc));
        Console.WriteLine("  (Silk: SilkAnalytics.GroupedMultiStatReduce, F32, fail-loud)");
    }

    Console.WriteLine();
    Console.WriteLine("=== Typed LINQ Grouped Aggregation ===");
    PrintFrameSummary(Analysis.AnalyzeGroupedAggregationWithTypedLinq(dsPath, sc));
    if (silk)
        Console.WriteLine("  (Silk N/A: typed LINQ shape has no direct Silk kernel; CPU reference path)");

    Console.WriteLine();
    sw.Stop();
    Console.WriteLine($"Total analysis time: {sw.Elapsed.TotalSeconds:F1}s");
}

void BenchStream(string dsPath, IncidentScenario sc)
{
    Console.WriteLine($"=== Streaming vs Eager Benchmark: {sc.Id} — {sc.Name} ===");
    Console.WriteLine($"Dataset: {dsPath}");
    Console.WriteLine();

    var chunkSizes = new[] { 10_000, 50_000, 100_000, 500_000 };

    // Window-heavy analysis (Sort + RollingMean + Shift + RollingMax)
    Console.WriteLine("  Degradation Ordering (window ops: Sort + RollingMean + Shift):");
    Console.WriteLine("  ChunkSize    Chunks    Elapsed      PeakMem       Rows");

    foreach (var cs in chunkSizes)
    {
        GC.Collect(2, GCCollectionMode.Forced, true);
        long peakMem = 0;
        int chunkCount = 0;
        long totalRows = 0;

        var sw = Stopwatch.StartNew();
        var qf = Analysis.AnalyzeDegradationOrdering(dsPath, sc);
        var stream = qf.AsStream(cs);

        // Synchronously enumerate to measure
        var enumerator = stream.GetAsyncEnumerator();
        try
        {
            while (true)
            {
                bool moved;
                try { moved = enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult(); }
                catch { break; }
                if (!moved) break;
                using (enumerator.Current)
                {
                    chunkCount++;
                    totalRows += enumerator.Current.RowCount;
                    long mem = GC.GetTotalMemory(false);
                    if (mem > peakMem) peakMem = mem;
                }
            }
        }
        finally { enumerator.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        sw.Stop();

        string fallback = chunkCount <= 1 ? " (FALLBACK)" : "";
        Console.WriteLine("  " + cs.ToString().PadRight(12) + chunkCount.ToString().PadLeft(8) + sw.ElapsedMilliseconds.ToString().PadLeft(8) + " ms " + (peakMem / 1024.0 / 1024.0).ToString("F2").PadLeft(10) + " MB " + totalRows.ToString("N0").PadLeft(10) + fallback);
        qf.Dispose();
    }

    // Filter-only prefix (no window ops) for contrast
    Console.WriteLine();
    Console.WriteLine("  Filter-only (no window ops):");
    Console.WriteLine("  ChunkSize    Chunks    Elapsed      PeakMem       Rows");

    var scenario = sc;
    foreach (var cs in chunkSizes)
    {
        GC.Collect(2, GCCollectionMode.Forced, true);
        long peakMem = 0;
        int chunkCount = 0;
        long totalRows = 0;

        var sw = Stopwatch.StartNew();
        var qf = Ingestion.LoadParquet(Path.Combine(dsPath, "requests.parquet"))
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(scenario.IncidentStart.Ticks))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(scenario.IncidentEnd.Ticks));
        var stream = qf.AsStream(cs);

        var enumerator = stream.GetAsyncEnumerator();
        try
        {
            while (true)
            {
                bool moved;
                try { moved = enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult(); }
                catch { break; }
                if (!moved) break;
                using (enumerator.Current)
                {
                    chunkCount++;
                    totalRows += enumerator.Current.RowCount;
                    long mem = GC.GetTotalMemory(false);
                    if (mem > peakMem) peakMem = mem;
                }
            }
        }
        finally { enumerator.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        sw.Stop();

        Console.WriteLine("  " + cs.ToString().PadRight(12) + chunkCount.ToString().PadLeft(8) + sw.ElapsedMilliseconds.ToString().PadLeft(8) + " ms " + (peakMem / 1024.0 / 1024.0).ToString("F2").PadLeft(10) + " MB " + totalRows.ToString("N0").PadLeft(10));
        qf.Dispose();
    }

    Console.WriteLine();
}

void BenchKernels(string dsPath, IncidentScenario sc)
{
    Console.WriteLine($"=== Kernel Vectorization Report: {sc.Id} — {sc.Name} ===");
    Console.WriteLine($"Dataset: {dsPath}");
    Console.WriteLine();

    DiagnosticsTracker.IsEnabled = true;

    // Analysis A: Degradation Ordering (QueryFrame pipeline — full kernel path)
    DiagnosticsTracker.ClearRecordedOperations();
    GC.Collect(2, GCCollectionMode.Forced, true);
    var sw = Stopwatch.StartNew();
    using (var qf = Analysis.AnalyzeDegradationOrdering(dsPath, sc))
    using (var frame = qf.Collect()) { }
    sw.Stop();
    var summaryA = DiagnosticsTracker.GetSummary();
    Console.WriteLine($"  Degradation Ordering ({sw.ElapsedMilliseconds}ms):");
    Console.WriteLine($"    Operations: {summaryA.TotalOperations} total, {summaryA.VectorizedOperations} vectorized, {summaryA.ScalarOperations} scalar");
    Console.WriteLine($"    Vectorization rate: {summaryA.VectorizationRate:F1}%");
    PrintTopOps(summaryA);

    // Analysis C: Saturation Ordering (Filter + Sort + RollingMax + Collect + typed LINQ GroupBy)
    DiagnosticsTracker.ClearRecordedOperations();
    GC.Collect(2, GCCollectionMode.Forced, true);
    sw.Restart();
    using (var satFrame = Analysis.AnalyzeSaturationOrdering(dsPath, sc)) { }
    sw.Stop();
    var summaryC = DiagnosticsTracker.GetSummary();
    Console.WriteLine($"  Saturation Ordering ({sw.ElapsedMilliseconds}ms):");
    Console.WriteLine($"    Operations: {summaryC.TotalOperations} total, {summaryC.VectorizedOperations} vectorized, {summaryC.ScalarOperations} scalar");
    Console.WriteLine($"    Vectorization rate: {summaryC.VectorizationRate:F1}%");
    PrintTopOps(summaryC);

    // Analysis D: Regional Partitioning (Filter + PercentRank + Collect + typed LINQ GroupBy)
    DiagnosticsTracker.ClearRecordedOperations();
    GC.Collect(2, GCCollectionMode.Forced, true);
    sw.Restart();
    using (var regFrame = Analysis.AnalyzeRegionalPartitioning(dsPath, sc)) { }
    sw.Stop();
    var summaryD = DiagnosticsTracker.GetSummary();
    Console.WriteLine($"  Regional Partitioning ({sw.ElapsedMilliseconds}ms):");
    Console.WriteLine($"    Operations: {summaryD.TotalOperations} total, {summaryD.VectorizedOperations} vectorized, {summaryD.ScalarOperations} scalar");
    Console.WriteLine($"    Vectorization rate: {summaryD.VectorizationRate:F1}%");
    PrintTopOps(summaryD);

    DiagnosticsTracker.IsEnabled = false;
    DiagnosticsTracker.ClearRecordedOperations();

    Console.WriteLine();
    Console.WriteLine("  Note: rank/quantile scalar fallback is expected. Hand-rolled C# loops");
    Console.WriteLine("  (Analyses B, E) run outside Nivara kernels and are not measured here.");
}

void PrintTopOps(OperationSummary summary)
{
    if (summary.KernelTypes.Count > 0)
    {
        Console.WriteLine("    Kernel types:");
        foreach (var kvp in summary.KernelTypes.OrderByDescending(kv => kv.Value).Take(5))
            Console.WriteLine($"      {kvp.Key}: {kvp.Value}");
    }
    if (summary.OperationTypes.Count > 0)
    {
        Console.WriteLine("    Operation types:");
        foreach (var kvp in summary.OperationTypes.OrderByDescending(kv => kv.Value).Take(5))
            Console.WriteLine($"      {kvp.Key}: {kvp.Value}");
    }
    Console.WriteLine();
}

void RunBenchmarkIteration(string name, int iters, int warmup, Func<NivaraFrame> run)
{
    Analysis.LastPhaseLine = "";
    var times = new double[iters];
    long rowCount = 0;
    int totalRuns = warmup + iters;
    for (int i = 0; i < totalRuns; i++)
    {
        GC.Collect(2, GCCollectionMode.Forced, true);
        var sw = Stopwatch.StartNew();
        using var frame = run();
        sw.Stop();
        rowCount = frame.RowCount;
        if (i >= warmup)
            times[i - warmup] = sw.Elapsed.TotalMilliseconds;
    }
    Console.WriteLine("  " + name.PadRight(24) + Median(times).ToString("F1").PadLeft(8) + " ms  (" + rowCount.ToString("N0") + " rows)");
    if (!string.IsNullOrEmpty(Analysis.LastPhaseLine))
        Console.WriteLine("    phases: " + Analysis.LastPhaseLine);
}

static double Median(double[] values)
{
    var sorted = (double[])values.Clone();
    Array.Sort(sorted);
    int mid = sorted.Length / 2;
    return sorted.Length % 2 == 0
        ? (sorted[mid - 1] + sorted[mid]) / 2.0
        : sorted[mid];
}

async Task Replay(string dsPath, IncidentScenario sc, int cs)
{
    Console.WriteLine($"Replaying scenario {sc.Id} — {sc.Name}");
    Console.WriteLine($"Chunk size: {cs}");

    var sw = Stopwatch.StartNew();
    int chunkCount = 0;
    long totalRows = 0;

    await foreach (var chunk in Ingestion.StreamChunks(Path.Combine(dsPath, "requests.parquet"), cs))
    {
        using (chunk)
        {
            chunkCount++;
            totalRows += chunk.RowCount;

            var firstTs = chunk.GetColumn<long>("Timestamp").GetValue(0);
            var lastTs = chunk.GetColumn<long>("Timestamp").GetValue(chunk.RowCount - 1);
            Console.WriteLine($"  Chunk {chunkCount}: {chunk.RowCount} rows [{firstTs}..{lastTs}]");
        }
    }

    sw.Stop();
    Console.WriteLine();
    Console.WriteLine($"Replayed {totalRows:N0} rows in {chunkCount} chunks ({sw.Elapsed.TotalSeconds:F1}s)");
}

void PrintFrameSummary(NivaraFrame frame)
{
    Console.WriteLine($"  Columns: {frame.ColumnNames.Count}  Rows: {frame.RowCount}");
    foreach (var name in frame.ColumnNames)
    {
        var col = frame.GetColumn(name);
        Console.WriteLine($"    {name}: {col.ElementType.Name} ({col.Length} values)");
    }
}

async Task<int> CompareAnalyses(string dsPath, IncidentScenario sc, int iters, int minPeriods)
{
    Console.WriteLine($"=== Compare: {sc.Id} — analytics are not GEMM ===");
    Console.WriteLine("OpenBLAS and CLBlast passes record host/device GEMM submits. A zero count is the result, not a missing run.");
    await RunManagedAnalysis(dsPath, sc, iters, minPeriods);
    if (!EnableOpenBlas(1, 1))
        return 1;
    try
    {
        Console.WriteLine("=== Compare pass: OpenBLAS (analytics) ===");
        Console.WriteLine("Analytics do not call GEMM. The timings below are the managed path with OpenBLAS registered. Do not record them as an OpenBLAS result. The submit count is the result.");
        BlasDispatch.Reset();
        await RunManagedAnalysis(dsPath, sc, iters, minPeriods);
        var stats = BlasDispatch.Snapshot();
        Console.WriteLine($"  OpenBLAS host GEMM submits: {stats.GemmCalls} GEMV submits: {stats.GemvCalls}");
    }
    finally
    {
        Nivara.Extensions.Blas.NivaraBlas.UseManaged();
    }

    var device = Nivara.Extensions.Blas.NivaraBlas.UseClBlast();
    if (device is null)
    {
        Console.Error.WriteLine($"CLBlast: compare requested a device pass but the session could not be opened: {Nivara.Extensions.Blas.NivaraBlas.LastDiagnostic ?? "unknown reason"}");
        return 1;
    }
    using (device)
    {
        Console.WriteLine("=== Compare pass: CLBlast (analytics) ===");
        Console.WriteLine("Analytics do not call GEMM. The timings below are the managed path with a CLBlast session open. Do not record them as a CLBlast result. The submit count is the result.");
        BlasDispatch.Reset();
        await RunManagedAnalysis(dsPath, sc, iters, minPeriods);
        Console.WriteLine($"  CLBlast session open ({device.DeviceName}). No device linear step was created on this analytics pass. Host GEMM submits: {BlasDispatch.Snapshot().GemmCalls}.");
    }
    Nivara.Extensions.Blas.NivaraBlas.UseManaged();
    await Analyze(dsPath, sc, false, 0, true, iters, silk: true, gpuForce: true, minPeriods, forceLabel: "forced (--compare silk pass)");
    return 0;
}

async Task RunManagedAnalysis(string dsPath, IncidentScenario sc, int iters, int minPeriods)
{
    BlasDispatch.Reset();
    await Analyze(dsPath, sc, false, 0, true, iters, silk: false, gpuForce: true, minPeriods);
    var stats = BlasDispatch.Snapshot();
    Console.WriteLine($"  Host GEMM submits: {stats.GemmCalls} GEMV submits: {stats.GemvCalls}");
}

async Task<int> CompareOnline(string dsPath, IncidentScenario sc, int cs, int rowBlocks, int openBlasThreads)
{
    Console.WriteLine($"=== Compare online GEMM: Linear({StreamixScenarios.OnlineFeatures}, {StreamixScenarios.OnlineFeatures}) bias off, batch 128 ===");
    Console.WriteLine("Silk has no GEMM on this path.");
    BlasDispatch.Reset();
    await RunOnlineOnly(dsPath, sc, cs, device: null);
    PrintHostDispatch("managed");
    Nivara.Extensions.Blas.NivaraBlas.UseManaged();

    if (!EnableOpenBlas(rowBlocks, openBlasThreads))
        return 1;
    try
    {
        BlasDispatch.Reset();
        await RunOnlineOnly(dsPath, sc, cs, device: null);
        PrintHostDispatch("OpenBLAS");
    }
    finally
    {
        Nivara.Extensions.Blas.NivaraBlas.UseManaged();
    }

    var device = Nivara.Extensions.Blas.NivaraBlas.UseClBlast();
    if (device is null)
    {
        Console.Error.WriteLine($"CLBlast: compare requested a device pass but the session could not be opened: {Nivara.Extensions.Blas.NivaraBlas.LastDiagnostic ?? "unknown reason"}");
        return 1;
    }
    using (device)
    {
        BlasDispatch.Reset();
        await RunOnlineOnly(dsPath, sc, cs, device);
        PrintHostDispatch("CLBlast");
    }
    Console.WriteLine("  Silk: no GEMM kernel on the online path.");
    return 0;
}

async Task RunOnlineOnly(string dsPath, IncidentScenario sc, int cs, Nivara.Extensions.Blas.ClBlastDeviceBlas? device)
{
    Console.WriteLine("--- Online AutoDiff ---");
    var sw = Stopwatch.StartNew();
    var summary = await StreamixScenarios.RunOnlineAutoDiffLearning(dsPath, sc, batchSize: 128, epochs: 1, device: device);
    sw.Stop();
    Console.WriteLine($"  Batches: {summary.TrainingBatches:N0}  Final loss: {summary.FinalLoss:F4}  Device GEMM submits: {summary.DeviceSubmits}");
    Console.WriteLine($"  Time: {sw.Elapsed.TotalSeconds:F1}s");
}

void PrintHostDispatch(string label)
{
    var stats = BlasDispatch.Snapshot();
    Console.WriteLine($"  {label} host GEMM submits: {stats.GemmCalls} GEMV submits: {stats.GemvCalls} last=({stats.LastM},{stats.LastN},{stats.LastK})");
}

bool EnableOpenBlas(int rowBlocks, int pool)
{
    if (Nivara.Extensions.Blas.NivaraBlas.UseOpenBlas(rowBlocks, pool) is null)
    {
        Console.Error.WriteLine($"OpenBLAS: requested but provider could not be registered: {Nivara.Extensions.Blas.NivaraBlas.LastDiagnostic ?? "unknown reason"}");
        return false;
    }
    Console.WriteLine($"OpenBLAS: enabled ({rowBlocks} row-block{(rowBlocks == 1 ? "" : "s")}, {pool} OpenBLAS thread{(pool == 1 ? "" : "s")})");
    if (rowBlocks > 1 && pool > 1)
        Console.WriteLine("OpenBLAS: row-blocks and OpenBLAS threads are both above 1 (two pools).");
    return true;
}

static string FormatDecisionTimes(GpuOffloadDecision decision)
    => decision.Offloaded
        ? $"est. cpu={decision.CpuMs:F1}ms silk={decision.GpuMs:F1}ms"
        : $"cpu={decision.CpuMs:F1}ms silk={decision.GpuMs:F1}ms";

async Task RunStreamixScenarios(string dsPath, IncidentScenario sc, int cs, Nivara.Extensions.Blas.ClBlastDeviceBlas? device)
{
    Console.WriteLine($"=== Streamix Scenarios: {sc.Id} — {sc.Name} ===");
    Console.WriteLine($"Dataset: {dsPath}");
    Console.WriteLine();

    Console.WriteLine("--- Scenario 1: Fault-Tolerant Streaming (Retry + Checkpoint) ---");
    var sw1 = Stopwatch.StartNew();
    var summary1 = await StreamixScenarios.RunFaultTolerantStreaming(dsPath, sc, cs);
    sw1.Stop();
    Console.WriteLine($"  Rows processed: {summary1.TotalRows:N0}  ({summary1.ChunksProcessed} chunks)");
    Console.WriteLine($"  Time: {sw1.Elapsed.TotalSeconds:F1}s");
    Console.WriteLine();

    Console.WriteLine("--- Scenario 2: Event-Time Windowed Analytics ---");
    var sw2 = Stopwatch.StartNew();
    var summary2 = await StreamixScenarios.RunWindowedAnalytics(dsPath, sc, cs);
    sw2.Stop();
    Console.WriteLine($"  Total rows: {summary2.TotalRows:N0}  ({summary2.Windows.Count} windows)");
    Console.WriteLine($"  Time: {sw2.Elapsed.TotalSeconds:F1}s");
    if (summary2.Windows.Count > 0)
    {
        var avgDuration = summary2.Windows.Average(w => w.AverageDurationMs);
        var avgRolling = summary2.Windows.Average(w => w.RollingAvgDurationMs);
        var avgErrorRate = summary2.Windows.Average(w => w.ErrorRate);
        Console.WriteLine($"  Avg duration: {avgDuration:F1}ms  Rolling avg: {avgRolling:F1}ms  Avg error rate: {avgErrorRate:P1}");
    }
    Console.WriteLine();

    Console.WriteLine("--- Scenario 3: Online AutoDiff Learning ---");
    Console.WriteLine($"  Model: Linear({StreamixScenarios.OnlineFeatures}, {StreamixScenarios.OnlineFeatures}) bias off, batch 128.");
    BlasDispatch.Reset();
    var sw3 = Stopwatch.StartNew();
    var summary3 = await StreamixScenarios.RunOnlineAutoDiffLearning(dsPath, sc, batchSize: 128, epochs: 3, device: device);
    sw3.Stop();
    var host = BlasDispatch.Snapshot();
    Console.WriteLine($"  Training batches: {summary3.TrainingBatches:N0}  Final loss: {summary3.FinalLoss:F4}");
    Console.WriteLine($"  Host GEMM submits: {host.GemmCalls}  Device GEMM submits: {summary3.DeviceSubmits}");
    Console.WriteLine($"  Time: {sw3.Elapsed.TotalSeconds:F1}s");
    Console.WriteLine();
}

static bool Is(string token, string name) => token.Equals(name, StringComparison.OrdinalIgnoreCase);

static bool IsValueFlag(string token) =>
    Is(token, "--dataset") || Is(token, "--scenario") || Is(token, "--scale") || Is(token, "--records")
    || Is(token, "--chunk-size") || Is(token, "--iterations") || Is(token, "--silk-policy")
    || Is(token, "--min-periods");

static bool IsBoolFlag(string token) =>
    Is(token, "--stream") || Is(token, "--benchmark") || Is(token, "--quick") || Is(token, "--silk")
    || Is(token, "--gpu-force") || Is(token, "--openblas") || Is(token, "--clblast") || Is(token, "--compare")
    || Is(token, "--check");

void PrintUsage()
{
    Console.WriteLine("Nivara Incident Lab");
    Console.WriteLine();
    Console.WriteLine("Usage:");
    Console.WriteLine("  NivaraIncident.Cli generate      --dataset <path> --scenario <A|B|C|D|all> [--scale <N>] [--records <N>]");
    Console.WriteLine("  NivaraIncident.Cli analyze       --dataset <path> --scenario <A|B|C|D|all> [--stream] [--chunk-size <N>] [--benchmark] [--quick] [--iterations <N>] [--silk] [--silk-policy <force|auto>] [--gpu-force] [--min-periods <N>] [--compare]");
    Console.WriteLine("  --silk-policy                    force|auto (grouped-aggregation offload decision; only valid with --silk)");
    Console.WriteLine("  --gpu-force                      shorthand for --silk-policy force (only valid with --silk)");
    Console.WriteLine("  --min-periods N                  rolling min-periods for Silk rolling demos (only valid with --silk)");
    Console.WriteLine("  NivaraIncident.Cli bench-stream  --dataset <path> --scenario <A|B|C|D|all>");
    Console.WriteLine("  NivaraIncident.Cli bench-kernels --dataset <path> --scenario <A|B|C|D|all>");
    Console.WriteLine("  NivaraIncident.Cli textbook      --dataset <path> --scenario <A|B|C|D|all> [--iterations <N>] [--quick] [--check]");
    Console.WriteLine("  textbook                         Span kernels over a projected Parquet read. Not a Nivara query. --check needs no dataset.");
    Console.WriteLine("  NivaraIncident.Cli replay        --dataset <path> --scenario <A|B|C|D|all> --chunk-size <N>");
    Console.WriteLine("  NivaraIncident.Cli streamix      --dataset <path> --scenario <A|B|C|D|all> [--chunk-size <N>] [--openblas] [--threads <N>] [--openblas-threads <N>] [--clblast] [--compare]");
    Console.WriteLine("  --openblas                   Register the OpenBLAS GEMM provider (opt-in, streamix only). Default off;");
    Console.WriteLine("  --threads N                  Nivara row-block count for --openblas. Optional, default 1. only valid with `--openblas`");
    Console.WriteLine("  --openblas-threads N         OpenBLAS pool size. Optional, default 1. only valid with `--openblas`");
    Console.WriteLine("  --clblast                    Open a CLBlast device session (opt-in, streamix, or analyze --benchmark --compare). Fails loudly if no GPU.");
    Console.WriteLine("  --compare                    Four passes: managed, OpenBLAS, CLBlast, Silk. streamix or analyze --benchmark.");
}

