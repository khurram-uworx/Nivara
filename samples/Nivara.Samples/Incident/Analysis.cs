using Nivara.Expressions;
using Nivara.IO;
using Nivara.Linq;
using Nivara.Operations;
using Nivara.Query;
using Nivara.Silk;
using System.Diagnostics;

namespace Nivara.Samples.Incident;

public sealed class RequestRow
{
    public long Timestamp { get; set; }
    public string Service { get; set; } = "";
    public string Endpoint { get; set; } = "";
    public double DurationMs { get; set; }
    public int StatusCode { get; set; }
    public string Region { get; set; } = "";
    public string TraceId { get; set; } = "";
    public bool IsRetry { get; set; }
    public double DurationPercentRank { get; set; }
}

public sealed class InstanceRow
{
    public long Timestamp { get; set; }
    public string Service { get; set; } = "";
    public string InstanceId { get; set; } = "";
    public string Region { get; set; } = "";
    public int ActiveRequests { get; set; }
    public int QueueDepth { get; set; }
    public int PeakQueueDepth { get; set; }
}

public static class Analysis
{
    public static GpuOffloadDecision? LastGpuOffloadDecision { get; private set; }

    /// <summary>
    /// Milliseconds spent inside the last Silk kernel call. Excludes the Parquet
    /// scan, filter, sort, and collect that precede it. Zero when that call did not run.
    /// </summary>
    public static double LastSilkKernelMilliseconds { get; private set; }

    /// <summary>Scan and operation times from the last query collect. Empty when that path did not record them.</summary>
    public static string LastPhaseLine { get; private set; } = "";

    static readonly string[] DegradationColumns = ["Timestamp", "Service", "Endpoint", "StatusCode"];
    static readonly string[] DeploymentColumns = ["Timestamp", "Service", "Endpoint", "StatusCode", "Region"];
    static readonly string[] GroupedColumns = ["Timestamp", "Service", "StatusCode", "DurationMs"];

    static void RememberPhases(QueryFrame query)
    {
        var line = query.GetExecutionDiagnostics()?.PhaseLine;
        if (!string.IsNullOrEmpty(line))
            LastPhaseLine = line;
    }

    static void CopyColumn<T>(NivaraColumn<T> column, Span<T> destination)
    {
        if (column.TryGetSpan(out var span) && span.Length == destination.Length)
        {
            span.CopyTo(destination);
            return;
        }
        for (int i = 0; i < destination.Length; i++)
            destination[i] = (T)column.GetValue(i)!;
    }

    public static QueryFrame AnalyzeDegradationOrdering(string datasetPath, IncidentScenario scenario)
    {
        var frame = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"), DegradationColumns);
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        return frame
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd))
            .Sort("Timestamp", SortDirection.Ascending)
            .RollingMean("StatusCode", "ErrorRate", 60)
            .Shift("ErrorRate", "PrevErrorRate", 1)
            .Select(
                ColumnExpressions.Col("Service"),
                ColumnExpressions.Col("Endpoint"),
                ColumnExpressions.Col("Timestamp"),
                ColumnExpressions.Col("StatusCode"),
                ColumnExpressions.Col("ErrorRate"),
                ColumnExpressions.Col("PrevErrorRate"));
    }

    /// <summary>
    /// Silk-backed degradation ordering. Uses <see cref="SilkAnalytics.RollingMean"/> for the
    /// rolling error-rate computation (F32, fail-loud if OpenCL unavailable). The CPU reference
    /// path is <see cref="AnalyzeDegradationOrdering"/>; this method demonstrates the library
    /// Silk knob on the same scenario window.
    /// </summary>
    public static NivaraFrame AnalyzeDegradationOrderingSilk(string datasetPath, IncidentScenario scenario, int minPeriods = 0)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        using var qf = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"), DegradationColumns);
        using var sorted = qf
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd))
            .Sort("Timestamp", SortDirection.Ascending)
            .Collect();
        RememberPhases(qf);

        var serviceCol = sorted.GetColumn<string>("Service");
        var endpointCol = sorted.GetColumn<string>("Endpoint");
        var timestampCol = sorted.GetColumn<long>("Timestamp");
        var statusCol = sorted.GetColumn<int>("StatusCode");

        int n = sorted.RowCount;
        var serviceOut = new string[n];
        var endpointOut = new string[n];
        var timestampOut = new long[n];
        var statusOut = new int[n];
        var statusFloats = new float[n];
        CopyColumn(serviceCol, serviceOut);
        CopyColumn(endpointCol, endpointOut);
        CopyColumn(timestampCol, timestampOut);
        CopyColumn(statusCol, statusOut);
        for (int i = 0; i < n; i++)
            statusFloats[i] = statusOut[i];

        using var runtime = new SilkRuntime();
        var kernel = Stopwatch.StartNew();
        var (means, valid) = SilkAnalytics.RollingMean(runtime, statusFloats, 60, minPeriods: minPeriods <= 0 ? 60 : minPeriods);
        kernel.Stop();
        LastSilkKernelMilliseconds = kernel.Elapsed.TotalMilliseconds;

        return ComposeDegradationOrderingResult(serviceOut, endpointOut, timestampOut, statusOut, means, valid);
    }

    internal static NivaraFrame ComposeDegradationOrderingResult(
        string[] services,
        string[] endpoints,
        long[] timestamps,
        int[] statusCodes,
        float[] means,
        bool[] valid)
    {
        int n = statusCodes.Length;
        var errorRate = new double?[n];
        var prevErrorRate = new double?[n];
        double? prev = null;
        for (int i = 0; i < n; i++)
        {
            double? current = valid[i] ? means[i] : null;
            errorRate[i] = current;
            prevErrorRate[i] = prev;
            prev = current;
        }

        return NivaraFrame.Create(
            ("Service", NivaraColumn.Create(services)),
            ("Endpoint", NivaraColumn.Create(endpoints)),
            ("Timestamp", NivaraColumn.Create(timestamps)),
            ("StatusCode", NivaraColumn.Create(statusCodes)),
            ("ErrorRate", NivaraColumn.CreateFromNullable(errorRate)),
            ("PrevErrorRate", NivaraColumn.CreateFromNullable(prevErrorRate)));
    }

    public static NivaraFrame AnalyzeDeploymentCorrelation(string datasetPath, IncidentScenario scenario)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        using var requestsQf = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"), DeploymentColumns);
        var requestQuery = requestsQf
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd))
            .Sort("Timestamp", SortDirection.Ascending);
        using var requests = requestQuery.Collect();
        RememberPhases(requestQuery);

        using var deployments = NivaraParquetReader.ReadParquet(Path.Combine(datasetPath, "deployments.parquet"));

        var requestTsCol = requests.GetColumn<long>("Timestamp");
        var requestSvcCol = requests.GetColumn<string>("Service");
        var requestEndpointCol = requests.GetColumn<string>("Endpoint");
        var requestStatusCol = requests.GetColumn<int>("StatusCode");
        var requestRegionCol = requests.GetColumn<string>("Region");

        var deployTsCol = deployments.GetColumn<long>("Timestamp");
        var deploySvcCol = deployments.GetColumn<string>("Service");
        var deployVerCol = deployments.GetColumn<string>("Version");

        var deployLookup = new Dictionary<string, (long Timestamp, string Version)>();
        for (int d = 0; d < deployments.RowCount; d++)
        {
            var svc = (string)deploySvcCol.GetValue(d)!;
            var ts = (long)deployTsCol.GetValue(d)!;
            if (!deployLookup.TryGetValue(svc, out var existing) || ts > existing.Timestamp)
                deployLookup[svc] = (ts, (string)deployVerCol.GetValue(d)!);
        }

        int rowCount = requests.RowCount;
        var serviceOut = new string[rowCount];
        var endpointOut = new string[rowCount];
        var timestampOut = new long[rowCount];
        var statusCodeOut = new int[rowCount];
        var regionOut = new string[rowCount];
        var deployVersionOut = new string[rowCount];
        var timeSinceDeployOut = new double[rowCount];
        var errorCategoryOut = new string[rowCount];

        CopyColumn(requestSvcCol, serviceOut);
        CopyColumn(requestEndpointCol, endpointOut);
        CopyColumn(requestTsCol, timestampOut);
        CopyColumn(requestStatusCol, statusCodeOut);
        CopyColumn(requestRegionCol, regionOut);
        for (int i = 0; i < rowCount; i++)
        {
            var svc = serviceOut[i];

            if (deployLookup.TryGetValue(svc, out var deploy) && deploy.Timestamp <= timestampOut[i])
            {
                deployVersionOut[i] = deploy.Version;
                timeSinceDeployOut[i] = TimeSpan.FromTicks(timestampOut[i] - deploy.Timestamp).TotalSeconds;
            }
            else
            {
                deployVersionOut[i] = "";
                timeSinceDeployOut[i] = -1;
            }

            errorCategoryOut[i] = statusCodeOut[i] switch
            {
                >= 500 => "server_error",
                >= 400 => "client_error",
                _ => "success"
            };
        }

        deployments.Dispose();

        return NivaraFrame.Create(
            ("Service", NivaraColumn.Create(serviceOut)),
            ("Endpoint", NivaraColumn.Create(endpointOut)),
            ("Timestamp", NivaraColumn.Create(timestampOut)),
            ("StatusCode", NivaraColumn.Create(statusCodeOut)),
            ("Region", NivaraColumn.Create(regionOut)),
            ("DeploymentVersion", NivaraColumn.Create(deployVersionOut)),
            ("TimeSinceDeploySec", NivaraColumn.Create(timeSinceDeployOut)),
            ("ErrorCategory", NivaraColumn.Create(errorCategoryOut)));
    }

    public static NivaraFrame AnalyzeSaturationOrdering(string datasetPath, IncidentScenario scenario)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        using var instanceQf = Ingestion.LoadParquet(Path.Combine(datasetPath, "instances.parquet"));
        using var instances = instanceQf
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd))
            .Sort("Timestamp", SortDirection.Ascending)
            .RollingMax("QueueDepth", "PeakQueueDepth", 10, new WindowSpec().PartitionBy("Service"))
            .Collect();

        var typedQuery = instances.Query<InstanceRow>();
        var grouped = typedQuery
            .GroupBy(r => r.Service)
            .Select(g => new
            {
                Service = g.Key,
                InstanceCount = g.Count(),
                PeakQueueDepth = g.Max(r => r.PeakQueueDepth),
                P50QueueDepth = g.Quantile(r => r.QueueDepth, 0.50),
                P95QueueDepth = g.Quantile(r => r.QueueDepth, 0.95),
                P99QueueDepth = g.Quantile(r => r.QueueDepth, 0.99),
                StdDevQueueDepth = g.StdDev(r => r.QueueDepth),
            });

        return grouped.Collect();
    }

    /// <summary>
    /// Silk-backed saturation ordering. Demonstrates <see cref="SilkAnalytics.RollingMax"/> as the
    /// library knob: the sample owns per-service partitioning (the kernel is flat), then the same
    /// typed LINQ aggregation is applied. CPU reference is <see cref="AnalyzeSaturationOrdering"/>.
    /// Fails loudly if OpenCL is unavailable.
    /// </summary>
    public static NivaraFrame AnalyzeSaturationOrderingSilk(string datasetPath, IncidentScenario scenario, int minPeriods = 0)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        using var instanceQf = Ingestion.LoadParquet(Path.Combine(datasetPath, "instances.parquet"));
        using var instances = instanceQf
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd))
            .Sort("Timestamp", SortDirection.Ascending)
            .Collect();

        var tsCol = instances.GetColumn<long>("Timestamp");
        var svcCol = instances.GetColumn<string>("Service");
        var instCol = instances.GetColumn<string>("InstanceId");
        var regionCol = instances.GetColumn<string>("Region");
        var activeCol = instances.GetColumn<int>("ActiveRequests");
        var queueCol = instances.GetColumn<int>("QueueDepth");

        int n = instances.RowCount;
        var timestampOut = new long[n];
        var serviceOut = new string[n];
        var instanceOut = new string[n];
        var regionOut = new string[n];
        var activeOut = new int[n];
        var queueOut = new int[n];

        for (int i = 0; i < n; i++)
        {
            timestampOut[i] = (long)tsCol.GetValue(i)!;
            serviceOut[i] = (string)svcCol.GetValue(i)!;
            instanceOut[i] = (string)instCol.GetValue(i)!;
            regionOut[i] = (string)regionCol.GetValue(i)!;
            activeOut[i] = (int)activeCol.GetValue(i)!;
            queueOut[i] = (int)queueCol.GetValue(i)!;
        }

        var byService = GroupRowIndicesByService(serviceOut);

        using var runtime = new SilkRuntime();
        var kernel = Stopwatch.StartNew();
        var rollingMaxByService = new Dictionary<string, (float[] Maxes, bool[] Valid)>(StringComparer.Ordinal);
        foreach (var (service, indices) in byService)
        {
            var values = new float[indices.Count];
            for (int j = 0; j < indices.Count; j++)
                values[j] = queueOut[indices[j]];

            // Default minPeriods=1 gives an expanding-window max (every row valid) — safe for the
            // non-nullable InstanceRow.PeakQueueDepth mapping and an explicit demo of the Silk knob.
            // CPU reference (AnalyzeSaturationOrdering) uses the query RollingMax default minPeriods
            // (= window size 10), which can emit null warmup rows; this demo path avoids nulls by
            // default and falls back to the raw QueueDepth when a window is not yet valid.
            var effectiveMinPeriods = minPeriods <= 0 ? 1 : minPeriods;
            rollingMaxByService[service] = SilkAnalytics.RollingMax(runtime, values, 10, minPeriods: effectiveMinPeriods);
        }
        kernel.Stop();
        LastSilkKernelMilliseconds = kernel.Elapsed.TotalMilliseconds;

        var peakOut = MapRollingMaxPeakQueueDepth(queueOut, byService, rollingMaxByService);
        return AggregateSaturationOrderingResult(timestampOut, serviceOut, instanceOut, regionOut, activeOut, queueOut, peakOut);
    }

    internal static Dictionary<string, List<int>> GroupRowIndicesByService(string[] serviceNames)
    {
        var byService = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < serviceNames.Length; i++)
        {
            if (!byService.TryGetValue(serviceNames[i], out var list))
            {
                list = new List<int>();
                byService[serviceNames[i]] = list;
            }

            list.Add(i);
        }

        return byService;
    }

    internal static int[] MapRollingMaxPeakQueueDepth(
        int[] queueDepths,
        Dictionary<string, List<int>> byService,
        IReadOnlyDictionary<string, (float[] Maxes, bool[] Valid)> rollingMaxByService)
    {
        var peakOut = new int[queueDepths.Length];
        foreach (var (service, indices) in byService)
        {
            var (maxes, valid) = rollingMaxByService[service];
            for (int j = 0; j < indices.Count; j++)
                peakOut[indices[j]] = valid[j] ? (int)MathF.Round(maxes[j]) : queueDepths[indices[j]];
        }

        return peakOut;
    }

    internal static NivaraFrame AggregateSaturationOrderingResult(
        long[] timestamps,
        string[] services,
        string[] instanceIds,
        string[] regions,
        int[] activeRequests,
        int[] queueDepths,
        int[] peakQueueDepths)
    {
        using var result = NivaraFrame.Create(
            ("Timestamp", NivaraColumn.Create(timestamps)),
            ("Service", NivaraColumn.Create(services)),
            ("InstanceId", NivaraColumn.Create(instanceIds)),
            ("Region", NivaraColumn.Create(regions)),
            ("ActiveRequests", NivaraColumn.Create(activeRequests)),
            ("QueueDepth", NivaraColumn.Create(queueDepths)),
            ("PeakQueueDepth", NivaraColumn.Create(peakQueueDepths)));

        var typedQuery = result.Query<InstanceRow>();
        var grouped = typedQuery
            .GroupBy(r => r.Service)
            .Select(g => new
            {
                Service = g.Key,
                InstanceCount = g.Count(),
                PeakQueueDepth = g.Max(r => r.PeakQueueDepth),
                P50QueueDepth = g.Quantile(r => r.QueueDepth, 0.50),
                P95QueueDepth = g.Quantile(r => r.QueueDepth, 0.95),
                P99QueueDepth = g.Quantile(r => r.QueueDepth, 0.99),
                StdDevQueueDepth = g.StdDev(r => r.QueueDepth),
            });

        return grouped.Collect();
    }

    public static NivaraFrame AnalyzeRegionalPartitioning(string datasetPath, IncidentScenario scenario)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        using var requestsQf = Ingestion.LoadParquet(
            Path.Combine(datasetPath, "requests.parquet"),
            "Timestamp", "Region", "DurationMs", "StatusCode");
        var requestQuery = requestsQf
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd))
            .PercentRank("DurationPercentRank",
                [new SortKey("DurationMs", SortDirection.Ascending)],
                "Region");
        using var requests = requestQuery.Collect();
        RememberPhases(requestQuery);

        return AggregateRegions(requests)
            .DenseRank("ErrorRank",
            [
                new SortKey("ErrorRate", SortDirection.Descending),
                new SortKey("Region", SortDirection.Ascending),
            ])
            .Collect();
    }

    static NivaraFrame AggregateRegions(NivaraFrame requests)
    {
        int n = requests.RowCount;
        var regions = new string[n];
        var durations = new double[n];
        var status = new int[n];
        var ranks = new double[n];
        CopyColumn(requests.GetColumn<string>("Region"), regions);
        CopyColumn(requests.GetColumn<double>("DurationMs"), durations);
        CopyColumn(requests.GetColumn<int>("StatusCode"), status);
        CopyColumn(requests.GetColumn<double>("DurationPercentRank"), ranks);

        var buckets = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < n; i++)
        {
            if (!buckets.TryGetValue(regions[i], out var list))
            {
                list = [];
                buckets[regions[i]] = list;
            }
            list.Add(i);
        }

        var names = buckets.Keys.ToArray();
        var totals = new int[names.Length];
        var errors = new int[names.Length];
        var rates = new double[names.Length];
        var p50 = new double[names.Length];
        var p95 = new double[names.Length];
        var maxRank = new double[names.Length];
        for (int g = 0; g < names.Length; g++)
        {
            var idx = buckets[names[g]];
            int total = idx.Count;
            int error = 0;
            double max = double.NegativeInfinity;
            var values = new double[total];
            for (int j = 0; j < total; j++)
            {
                int row = idx[j];
                values[j] = durations[row];
                if (status[row] >= 500)
                    error++;
                if (ranks[row] > max)
                    max = ranks[row];
            }
            Array.Sort(values);
            totals[g] = total;
            errors[g] = error;
            rates[g] = total == 0 ? 0 : (double)error / total;
            p50[g] = total == 0 ? 0 : LinearQuantile(values, 0.50);
            p95[g] = total == 0 ? 0 : LinearQuantile(values, 0.95);
            maxRank[g] = total == 0 ? 0 : max;
        }

        return NivaraFrame.Create(
            ("Region", NivaraColumn.Create(names)),
            ("TotalRequests", NivaraColumn.Create(totals)),
            ("ErrorCount", NivaraColumn.Create(errors)),
            ("ErrorRate", NivaraColumn.Create(rates)),
            ("P50Duration", NivaraColumn.Create(p50)),
            ("P95Duration", NivaraColumn.Create(p95)),
            ("MaxDurationPercentRank", NivaraColumn.Create(maxRank)));
    }

    static double LinearQuantile(double[] sorted, double q)
    {
        if (sorted.Length <= 1)
            return sorted.Length == 0 ? 0 : sorted[0];
        double position = q * (sorted.Length - 1);
        int lower = (int)position;
        double fraction = position - lower;
        int upper = fraction == 0d ? lower : lower + 1;
        return sorted[lower] + fraction * (sorted[upper] - sorted[lower]);
    }

    public static NivaraFrame AnalyzeGroupedAggregation(
        string datasetPath, IncidentScenario scenario, bool useSilk = false, bool gpuForce = true, string? forceLabel = null)
    {
        using var frame = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"), GroupedColumns);
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        var groupedQuery = frame
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd));
        using var result = groupedQuery.Collect();
        RememberPhases(groupedQuery);

        var serviceCol = result.GetColumn<string>("Service");
        var statusCol = result.GetColumn<int>("StatusCode");
        var durationCol = result.GetColumn<double>("DurationMs");

        var rowCount = result.RowCount;
        var serviceNames = new string[rowCount];
        var statusCodes = new int[rowCount];
        var durationValues = new double[rowCount];
        var durations = new float[rowCount];
        CopyColumn(serviceCol, serviceNames);
        CopyColumn(statusCol, statusCodes);
        CopyColumn(durationCol, durationValues);
        for (int i = 0; i < rowCount; i++)
            durations[i] = (float)durationValues[i];

        var serviceToId = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var s in serviceNames)
        {
            if (!serviceToId.ContainsKey(s))
                serviceToId[s] = serviceToId.Count;
        }
        var serviceIds = new int[rowCount];
        for (int i = 0; i < rowCount; i++)
            serviceIds[i] = serviceToId[serviceNames[i]];

        var groupCount = serviceToId.Count;

        if (rowCount == 0 || groupCount == 0)
        {
            LastGpuOffloadDecision = new GpuOffloadDecision(
                false, "empty result", 0, 0, 0, "grouped_hash_reduce_partial");
            return NivaraFrame.Create(
                ("Service", NivaraColumn.Create(Array.Empty<string>())),
                ("ErrorRate", NivaraColumn.Create(Array.Empty<double>())),
                ("AvgDurationMs", NivaraColumn.Create(Array.Empty<double>())),
                ("TotalRequests", NivaraColumn.Create(Array.Empty<int>())));
        }

        long transferBytes = (long)rowCount * (sizeof(int) + sizeof(int) + sizeof(float));
        double sampleMs = SilkProfitability.CalibrateCpuMs(serviceIds, statusCodes, durations, groupCount, SilkProfitability.SampleSize);
        double estimatedCpuMs = SilkProfitability.EstimateCpuMs(sampleMs, Math.Min(SilkProfitability.SampleSize, rowCount), rowCount);
        double estimatedGpuMs = SilkProfitability.EstimateGpuMs(rowCount, transferBytes);
        var force = useSilk && gpuForce;
        var (offload, reason, _, _) = SilkProfitability.Decide(
            useSilk, force, estimatedCpuMs, estimatedGpuMs, forceLabel ?? "forced (--gpu-force)");

        bool usedGpu = false;
        double cpuMs = 0;
        double gpuMs = 0;
        Dictionary<string, (int Errors, int Total, double TotalDuration)> services;

        if (!offload)
        {
            (services, cpuMs) = AggregateOnCpu(serviceNames, statusCodes, durationValues, rowCount);
            if (!useSilk)
                reason = "silk not requested";
        }
        else
        {
            services = [];
            var swGpu = System.Diagnostics.Stopwatch.StartNew();
            using var runtime = new SilkRuntime();
            var kernel = System.Diagnostics.Stopwatch.StartNew();
            var (counts, errors, sums) = SilkAnalytics.GroupedHashReduce(
                runtime, serviceIds, statusCodes, durations, groupCount);
            kernel.Stop();
            LastSilkKernelMilliseconds = kernel.Elapsed.TotalMilliseconds;

            var idToService = new string[groupCount];
            foreach (var kvp in serviceToId)
                idToService[kvp.Value] = kvp.Key;

            for (int g = 0; g < groupCount; g++)
                services[idToService[g]] = (errors[g], counts[g], sums[g]);

            usedGpu = true;
            gpuMs = swGpu.Elapsed.TotalMilliseconds;
            cpuMs = estimatedCpuMs;
        }

        LastGpuOffloadDecision = new GpuOffloadDecision(
            usedGpu, reason, cpuMs, gpuMs, transferBytes,
            "grouped_hash_reduce_partial");

        var svcNames = services.Keys.OrderBy(k => k, StringComparer.Ordinal).ToArray();
        var errorRates = svcNames.Select(s => services[s].Total > 0 ? (double)services[s].Errors / services[s].Total : 0).ToArray();
        var avgDurations = svcNames.Select(s => services[s].Total > 0 ? services[s].TotalDuration / services[s].Total : 0).ToArray();

        return NivaraFrame.Create(
            ("Service", NivaraColumn.Create(svcNames)),
            ("ErrorRate", NivaraColumn.Create(errorRates)),
            ("AvgDurationMs", NivaraColumn.Create(avgDurations)),
            ("TotalRequests", NivaraColumn.Create(svcNames.Select(s => services[s].Total).ToArray())));

        static (Dictionary<string, (int Errors, int Total, double TotalDuration)> Services, double CpuMs)
            AggregateOnCpu(string[] serviceNames, int[] statusCodes, double[] durations, int rowCount)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var aggregated = new Dictionary<string, (int Errors, int Total, double TotalDuration)>();
            for (int i = 0; i < rowCount; i++)
            {
                var svc = serviceNames[i];
                if (!aggregated.TryGetValue(svc, out var acc))
                    acc = (0, 0, 0);
                acc.Total++;
                acc.TotalDuration += durations[i];
                if (statusCodes[i] >= 500) acc.Errors++;
                aggregated[svc] = acc;
            }
            sw.Stop();
            return (aggregated, sw.Elapsed.TotalMilliseconds);
        }
    }

    public static NivaraFrame AnalyzeGroupedAggregationWithTypedLinq(string datasetPath, IncidentScenario scenario)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        using var frame = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"));
        using var collected = frame
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd))
            .PercentRank("DurationPercentRank",
                [new SortKey("DurationMs", SortDirection.Ascending)],
                "Service")
            .Collect();

        var typedQuery = collected.Query<RequestRow>();

        var grouped = typedQuery
            .GroupBy(r => r.Service)
            .Select(g => new
            {
                Service = g.Key,
                TotalRequests = g.Count(),
                ErrorCount = g.Sum(r => r.StatusCode >= 500 ? 1 : 0),
                AvgDuration = g.Average(r => r.DurationMs),
            });

        return grouped.Collect();
    }

    /// <summary>
    /// Silk-backed grouped multi-stat aggregation. Demonstrates
    /// <see cref="SilkAnalytics.GroupedMultiStatReduce"/> (counts, errors, sum, sumsq, min, max)
    /// as a library knob. CPU reference for grouped aggregation is
    /// <see cref="AnalyzeGroupedAggregation"/>; this method exposes the richer multistat surface.
    /// Fails loudly if OpenCL is unavailable.
    /// </summary>
    public static NivaraFrame AnalyzeGroupedAggregationMultiStatSilk(string datasetPath, IncidentScenario scenario)
    {
        using var frame = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"), GroupedColumns);
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        var groupedQuery = frame
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd));
        using var result = groupedQuery.Collect();
        RememberPhases(groupedQuery);

        var serviceCol = result.GetColumn<string>("Service");
        var statusCol = result.GetColumn<int>("StatusCode");
        var durationCol = result.GetColumn<double>("DurationMs");

        var rowCount = result.RowCount;
        var serviceNames = new string[rowCount];
        var statusCodes = new int[rowCount];
        var durationValues = new double[rowCount];
        var durations = new float[rowCount];
        CopyColumn(serviceCol, serviceNames);
        CopyColumn(statusCol, statusCodes);
        CopyColumn(durationCol, durationValues);
        for (int i = 0; i < rowCount; i++)
            durations[i] = (float)durationValues[i];

        var serviceToId = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var s in serviceNames)
        {
            if (!serviceToId.ContainsKey(s))
                serviceToId[s] = serviceToId.Count;
        }

        var serviceIds = new int[rowCount];
        for (int i = 0; i < rowCount; i++)
            serviceIds[i] = serviceToId[serviceNames[i]];

        var groupCount = serviceToId.Count;
        if (rowCount == 0 || groupCount == 0)
            return CreateEmptyGroupedAggregationMultiStatResult();

        using var runtime = new SilkRuntime();
        var kernel = Stopwatch.StartNew();
        var (counts, errors, sums, sumsq, mins, maxs) = SilkAnalytics.GroupedMultiStatReduce(
            runtime, serviceIds, statusCodes, durations, groupCount);
        kernel.Stop();
        LastSilkKernelMilliseconds = kernel.Elapsed.TotalMilliseconds;

        return ComposeGroupedAggregationMultiStatResult(serviceToId, counts, errors, sums, sumsq, mins, maxs);
    }

    internal static NivaraFrame CreateEmptyGroupedAggregationMultiStatResult()
    {
        return NivaraFrame.Create(
            ("Service", NivaraColumn.Create(Array.Empty<string>())),
            ("Count", NivaraColumn.Create(Array.Empty<int>())),
            ("Errors", NivaraColumn.Create(Array.Empty<int>())),
            ("SumDurationMs", NivaraColumn.Create(Array.Empty<float>())),
            ("SumSqDurationMs", NivaraColumn.Create(Array.Empty<float>())),
            ("MinDurationMs", NivaraColumn.Create(Array.Empty<float>())),
            ("MaxDurationMs", NivaraColumn.Create(Array.Empty<float>())));
    }

    internal static NivaraFrame ComposeGroupedAggregationMultiStatResult(
        Dictionary<string, int> serviceToId,
        int[] counts,
        int[] errors,
        float[] sums,
        float[] sumsq,
        float[] mins,
        float[] maxs)
    {
        var groupCount = serviceToId.Count;
        var idToService = new string[groupCount];
        foreach (var kvp in serviceToId)
            idToService[kvp.Value] = kvp.Key;

        var svcNames = idToService.OrderBy(s => s, StringComparer.Ordinal).ToArray();
        var orderedCounts = new int[svcNames.Length];
        var orderedErrors = new int[svcNames.Length];
        var orderedSums = new float[svcNames.Length];
        var orderedSumsq = new float[svcNames.Length];
        var orderedMins = new float[svcNames.Length];
        var orderedMaxs = new float[svcNames.Length];
        for (int i = 0; i < svcNames.Length; i++)
        {
            int g = serviceToId[svcNames[i]];
            orderedCounts[i] = counts[g];
            orderedErrors[i] = errors[g];
            orderedSums[i] = sums[g];
            orderedSumsq[i] = sumsq[g];
            orderedMins[i] = mins[g];
            orderedMaxs[i] = maxs[g];
        }

        return NivaraFrame.Create(
            ("Service", NivaraColumn.Create(svcNames)),
            ("Count", NivaraColumn.Create(orderedCounts)),
            ("Errors", NivaraColumn.Create(orderedErrors)),
            ("SumDurationMs", NivaraColumn.Create(orderedSums)),
            ("SumSqDurationMs", NivaraColumn.Create(orderedSumsq)),
            ("MinDurationMs", NivaraColumn.Create(orderedMins)),
            ("MaxDurationMs", NivaraColumn.Create(orderedMaxs)));
    }
}
