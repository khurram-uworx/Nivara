using Nivara.IO;
using Nivara.Samples.Incident;
using Parquet;
using Parquet.Schema;
using System.Diagnostics;
using System.Numerics.Tensors;

namespace NivaraIncident;

/// <summary>
/// Textbook edge of the incident analyses: one projected Parquet scan per analysis, then span kernels.
/// Not a Nivara query. The other edge is <c>Python/benchmark.py</c>.
/// </summary>
public static class TextbookBenchmark
{
    public readonly record struct AnalysisFigure(string Label, long Rows, double MedianMilliseconds, double Digest);

    public static async Task<int> RunAsync(string datasetPath, IncidentScenario scenario, int iterations)
    {
        ArgumentNullException.ThrowIfNull(scenario);
        if (iterations < 1)
            throw new ArgumentOutOfRangeException(nameof(iterations));

        string requests = Path.Combine(datasetPath, "requests.parquet");
        string deployments = Path.Combine(datasetPath, "deployments.parquet");
        string instances = Path.Combine(datasetPath, "instances.parquet");
        foreach (string path in new[] { requests, deployments, instances })
        {
            if (!File.Exists(path))
            {
                Console.Error.WriteLine($"Missing {path}. Generate the dataset first.");
                return 1;
            }
        }

        long start = scenario.IncidentStart.Ticks;
        long end = scenario.IncidentEnd.Ticks;
        Console.WriteLine($"=== Benchmark: Textbook .NET (1 warmup + {iterations} iterations, median) ===");
        Console.WriteLine($"Dataset: {datasetPath}");
        Console.WriteLine($"Scenario: {scenario.Id} - {scenario.Name}");
        Console.WriteLine("Each figure includes its own projected Parquet read. Not a Nivara query.");
        Console.WriteLine();

        var figures = new AnalysisFigure[5];
        figures[0] = await Time("Degradation Ordering", iterations, () => DegradationAsync(requests, start, end));
        figures[1] = await Time("Deployment Correlation", iterations, () => DeploymentAsync(requests, deployments, start, end));
        figures[2] = await Time("Saturation Ordering", iterations, () => SaturationAsync(instances, start, end));
        figures[3] = await Time("Regional Partitioning", iterations, () => RegionalAsync(requests, start, end));
        figures[4] = await Time("Grouped Aggregation", iterations, () => GroupedFigureAsync(requests, start, end));

        double total = 0;
        foreach (var figure in figures)
        {
            Console.WriteLine($"  {figure.Label,-24} {figure.MedianMilliseconds,8:F1} ms  ({figure.Rows} rows)");
            total += figure.MedianMilliseconds;
        }

        Console.WriteLine();
        Console.WriteLine($"  {"Median sum:",-24} {total,8:F1} ms");
        Console.WriteLine(
            $"  Fingerprint: degradation={figures[0].Digest:G17} deployment={figures[1].Digest:G17} saturation={figures[2].Digest:G17} regional={figures[3].Digest:G17} grouped={figures[4].Digest:G17}");
        return 0;
    }

    public static async Task<long> CountFilteredRequestsAsync(string datasetPath, IncidentScenario scenario)
    {
        var table = await ReadWindow(
            Path.Combine(datasetPath, "requests.parquet"),
            scenario.IncidentStart.Ticks,
            scenario.IncidentEnd.Ticks,
            []);
        return table.Timestamp.Length;
    }

    public static async Task<TextbookKernels.ServiceAggregate[]> GroupedAsync(string datasetPath, IncidentScenario scenario)
    {
        var table = await ReadWindow(
            Path.Combine(datasetPath, "requests.parquet"),
            scenario.IncidentStart.Ticks,
            scenario.IncidentEnd.Ticks,
            ["Service", "StatusCode", "DurationMs"]);
        return TextbookKernels.GroupByService(table.Codes("Service"), table.Ints("StatusCode"), table.Doubles("DurationMs"), table.Names("Service"));
    }

    static async Task<AnalysisFigure> Time(string label, int iterations, Func<Task<KernelResult>> work)
    {
        var warmup = await work();
        var samples = new double[iterations];
        KernelResult last = warmup;
        for (int i = 0; i < iterations; i++)
        {
            long started = Stopwatch.GetTimestamp();
            last = await work();
            samples[i] = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        }

        Array.Sort(samples);
        double median = samples.Length % 2 == 1
            ? samples[samples.Length / 2]
            : (samples[samples.Length / 2 - 1] + samples[samples.Length / 2]) / 2;
        return new AnalysisFigure(label, last.Rows, median, last.Digest);
    }

    static async Task<KernelResult> DegradationAsync(string path, long start, long end)
    {
        var table = await ReadWindow(path, start, end, ["Service", "Endpoint", "StatusCode"]);
        int n = table.Timestamp.Length;
        if (n == 0)
            return new KernelResult(0, 0);

        var order = OrderBy(table.Timestamp);
        var status = table.Ints("StatusCode");
        var sortedStatus = new int[n];
        for (int i = 0; i < n; i++)
            sortedStatus[i] = status[order[i]];

        var means = new double[n];
        TextbookKernels.RollingMean(sortedStatus, TextbookKernels.RollingMeanWindow, means);
        double digest = n < TextbookKernels.RollingMeanWindow
            ? 0
            : TensorPrimitives.Sum(means.AsSpan(TextbookKernels.RollingMeanWindow - 1));
        digest += table.Codes("Service")[order[0]] + table.Codes("Endpoint")[order[^1]];
        return new KernelResult(n, digest);
    }

    static async Task<KernelResult> DeploymentAsync(string requestsPath, string deploymentsPath, long start, long end)
    {
        var requests = await ReadWindow(requestsPath, start, end, ["Service", "StatusCode"]);
        var deployments = await ReadWindow(deploymentsPath, long.MinValue, long.MaxValue, ["Service", "Version"]);
        int n = requests.Timestamp.Length;
        if (n == 0)
            return new KernelResult(0, 0);

        var latestTicks = new long[requests.Names("Service").Length];
        var found = new bool[latestTicks.Length];
        Array.Fill(latestTicks, long.MinValue);
        var deployService = deployments.Names("Service");
        var deployCodes = deployments.Codes("Service");
        var deployTicks = deployments.Timestamp;
        var requestNames = requests.Names("Service");
        var byName = new Dictionary<string, int>(requestNames.Length, StringComparer.Ordinal);
        for (int i = 0; i < requestNames.Length; i++)
            byName[requestNames[i]] = i;

        for (int i = 0; i < deployCodes.Length; i++)
        {
            if (!byName.TryGetValue(deployService[deployCodes[i]], out int code))
                continue;
            if (!found[code] || deployTicks[i] > latestTicks[code])
            {
                found[code] = true;
                latestTicks[code] = deployTicks[i];
            }
        }

        var service = requests.Codes("Service");
        var status = requests.Ints("StatusCode");
        var ticks = requests.Timestamp;
        double digest = 0;
        int server = 0;
        for (int i = 0; i < n; i++)
        {
            int code = service[i];
            digest += TextbookKernels.TimeSinceDeploySeconds(ticks[i], latestTicks[code], found[code]);
            if (TextbookKernels.ErrorCategory(status[i]) == 2)
                server++;
        }

        return new KernelResult(n, digest + server);
    }

    static async Task<KernelResult> SaturationAsync(string path, long start, long end)
    {
        var table = await ReadWindow(path, start, end, ["Service", "QueueDepth"]);
        var rows = TextbookKernels.ByServiceQueue(table.Codes("Service"), table.Ints("QueueDepth"), table.Names("Service"));
        double digest = 0;
        foreach (var row in rows)
            digest += row.P99QueueDepth + (row.PeakQueueDepth ?? 0) + (row.StdDevQueueDepth ?? 0);
        return new KernelResult(rows.Length, digest);
    }

    static async Task<KernelResult> RegionalAsync(string path, long start, long end)
    {
        var table = await ReadWindow(path, start, end, ["Region", "StatusCode", "DurationMs"]);
        var rows = TextbookKernels.ByRegion(table.Codes("Region"), table.Ints("StatusCode"), table.Doubles("DurationMs"), table.Names("Region"));
        double digest = 0;
        foreach (var row in rows)
            digest += row.ErrorRate + row.P95Duration + row.ErrorRank;
        return new KernelResult(rows.Length, digest);
    }

    static async Task<KernelResult> GroupedFigureAsync(string path, long start, long end)
    {
        var table = await ReadWindow(path, start, end, ["Service", "StatusCode", "DurationMs"]);
        var rows = TextbookKernels.GroupByService(table.Codes("Service"), table.Ints("StatusCode"), table.Doubles("DurationMs"), table.Names("Service"));
        double digest = 0;
        long total = 0;
        foreach (var row in rows)
        {
            digest += row.ErrorRate + row.AvgDurationMs;
            total += row.Count;
        }

        return new KernelResult(rows.Length, digest + total);
    }

    static int[] OrderBy(long[] keys)
    {
        int n = keys.Length;
        var order = new int[n];
        var copy = new long[n];
        keys.AsSpan().CopyTo(copy);
        for (int i = 0; i < n; i++)
            order[i] = i;
        Array.Sort(copy, order);
        return order;
    }

    static async Task<WindowTable> ReadWindow(string path, long start, long end, string[] columns)
    {
        await using var stream = new FileStream(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 1024 * 1024,
            FileOptions.SequentialScan);
        await using var reader = await ParquetReader.CreateAsync(stream, null!, leaveStreamOpen: true);
        DataField[] fields = reader.Schema.GetDataFields();
        DataField timestampField = Require(fields, "Timestamp");
        var requested = new DataField[columns.Length];
        for (int i = 0; i < columns.Length; i++)
            requested[i] = Require(fields, columns[i]);

        // One reader, one stream. Reopening the footer per 10,000-row group costs more than the decode.
        var kept = new List<GroupSlice>(reader.RowGroupCount);
        for (int group = 0; group < reader.RowGroupCount; group++)
        {
            using var rowGroup = reader.OpenRowGroupReader(group);
            if (!Overlaps(rowGroup, timestampField, start, end))
                continue;
            kept.Add(await ReadGroup(stream, rowGroup, timestampField, requested, start, end));
        }

        return WindowTable.Concat(kept, columns);
    }

    static async Task<GroupSlice> ReadGroup(FileStream file, ParquetRowGroupReader rowGroup, DataField timestampField, DataField[] columns, long start, long end)
    {
        int length = checked((int)rowGroup.RowCount);
        long[] timestamp = await ReadLongs(rowGroup, timestampField, length);
        int keep = 0;
        for (int i = 0; i < length; i++)
        {
            long ticks = timestamp[i];
            if (ticks >= start && ticks <= end)
                keep++;
        }

        if (keep == 0)
            return new GroupSlice(0, columns);

        var raw = new Dictionary<string, Array>(columns.Length, StringComparer.Ordinal);
        var rawCodes = new Dictionary<string, DictionaryColumnReader.Decoded>(StringComparer.Ordinal);
        foreach (var field in columns)
        {
            if (IsString(field) && DictionaryColumnReader.TryRead(file.SafeFileHandle, file.Length, rowGroup, field, length, out var decoded))
                rawCodes[field.Name] = decoded;
            else
                raw[field.Name] = await ReadColumn(rowGroup, field, length);
        }

        var slice = new GroupSlice(keep, columns, rawCodes);
        int written = 0;
        for (int i = 0; i < length; i++)
        {
            long ticks = timestamp[i];
            if (ticks < start || ticks > end)
                continue;
            slice.Timestamp[written] = ticks;
            foreach (var field in columns)
            {
                if (slice.Codes.TryGetValue(field.Name, out var coded))
                    coded[written] = rawCodes[field.Name].Codes[i];
                else
                    slice.Copy(field, raw[field.Name], i, written);
            }

            written++;
        }

        return slice;
    }

    static bool Overlaps(ParquetRowGroupReader rowGroup, DataField timestampField, long start, long end)
    {
        try
        {
            var stats = rowGroup.GetStatistics(timestampField);
            if (stats?.MinValue is long min && stats.MaxValue is long max)
                return max >= start && min <= end;
        }
        catch (ParquetException)
        {
            return true;
        }

        return true;
    }

    static async Task<Array> ReadColumn(ParquetRowGroupReader rowGroup, DataField field, int length)
    {
        if (IsString(field))
        {
            var values = new string[length];
            await rowGroup.ReadAsync(field, values, cancellationToken: CancellationToken.None);
            return values;
        }

        var clr = Nullable.GetUnderlyingType(field.ClrType) ?? field.ClrType;
        if (clr == typeof(int))
            return await ReadInts(rowGroup, field, length);
        if (clr == typeof(long))
            return await ReadLongs(rowGroup, field, length);
        if (clr == typeof(double))
            return await ReadDoubles(rowGroup, field, length);
        throw new InvalidDataException($"Column '{field.Name}' has unsupported type {field.ClrType}.");
    }

    static async Task<long[]> ReadLongs(ParquetRowGroupReader rowGroup, DataField field, int length)
    {
        if (!field.IsNullable)
        {
            var values = new long[length];
            await rowGroup.ReadAsync<long>(field, values);
            return values;
        }

        var nullable = new long?[length];
        await rowGroup.ReadAsync<long>(field, nullable);
        var dense = new long[length];
        for (int i = 0; i < length; i++)
            dense[i] = nullable[i] ?? throw new InvalidDataException($"Column '{field.Name}' row {i} is null.");
        return dense;
    }

    static async Task<int[]> ReadInts(ParquetRowGroupReader rowGroup, DataField field, int length)
    {
        if (!field.IsNullable)
        {
            var values = new int[length];
            await rowGroup.ReadAsync<int>(field, values);
            return values;
        }

        var nullable = new int?[length];
        await rowGroup.ReadAsync<int>(field, nullable);
        var dense = new int[length];
        for (int i = 0; i < length; i++)
            dense[i] = nullable[i] ?? throw new InvalidDataException($"Column '{field.Name}' row {i} is null.");
        return dense;
    }

    static async Task<double[]> ReadDoubles(ParquetRowGroupReader rowGroup, DataField field, int length)
    {
        if (!field.IsNullable)
        {
            var values = new double[length];
            await rowGroup.ReadAsync<double>(field, values);
            return values;
        }

        var nullable = new double?[length];
        await rowGroup.ReadAsync<double>(field, nullable);
        var dense = new double[length];
        for (int i = 0; i < length; i++)
            dense[i] = nullable[i] ?? throw new InvalidDataException($"Column '{field.Name}' row {i} is null.");
        return dense;
    }

    static bool IsString(DataField field)
    {
        var clr = Nullable.GetUnderlyingType(field.ClrType) ?? field.ClrType;
        return clr == typeof(string) || clr == typeof(ReadOnlyMemory<char>);
    }

    static DataField Require(DataField[] fields, string name)
    {
        foreach (var field in fields)
        {
            if (string.Equals(field.Name, name, StringComparison.Ordinal))
                return field;
        }

        throw new InvalidDataException($"Column '{name}' is not in the Parquet schema.");
    }

    readonly record struct KernelResult(long Rows, double Digest);

    sealed class GroupSlice
    {
        public GroupSlice(int count, DataField[] columns, Dictionary<string, DictionaryColumnReader.Decoded>? dictionaryColumns = null)
        {
            Timestamp = new long[count];
            foreach (var field in columns)
            {
                if (dictionaryColumns?.ContainsKey(field.Name) == true)
                {
                    Codes[field.Name] = new int[count];
                    DictionaryNames[field.Name] = dictionaryColumns[field.Name].Names;
                }
                else if (IsString(field))
                    Strings[field.Name] = new string[count];
                else if ((Nullable.GetUnderlyingType(field.ClrType) ?? field.ClrType) == typeof(double))
                    Doubles[field.Name] = new double[count];
                else
                    Ints[field.Name] = new int[count];
            }
        }

        public long[] Timestamp { get; }
        public Dictionary<string, int[]> Ints { get; } = new(StringComparer.Ordinal);
        public Dictionary<string, double[]> Doubles { get; } = new(StringComparer.Ordinal);
        public Dictionary<string, string[]> Strings { get; } = new(StringComparer.Ordinal);
        public Dictionary<string, int[]> Codes { get; } = new(StringComparer.Ordinal);
        public Dictionary<string, string[]> DictionaryNames { get; } = new(StringComparer.Ordinal);

        public void Copy(DataField field, Array source, int from, int to)
        {
            if (Strings.TryGetValue(field.Name, out var texts))
            {
                var value = ((string[])source)[from];
                texts[to] = value ?? throw new InvalidDataException($"Column '{field.Name}' row {from} is null.");
                return;
            }

            if (Doubles.TryGetValue(field.Name, out var doubles))
            {
                doubles[to] = ((double[])source)[from];
                return;
            }

            var ints = Ints[field.Name];
            ints[to] = source is int[] intSource ? intSource[from] : checked((int)((long[])source)[from]);
        }
    }

    sealed class WindowTable
    {
        WindowTable(long[] timestamp, Dictionary<string, int[]> ints, Dictionary<string, double[]> doubles, Dictionary<string, int[]> codes, Dictionary<string, string[]> names)
        {
            Timestamp = timestamp;
            this.ints = ints;
            this.doubles = doubles;
            this.codes = codes;
            this.names = names;
        }

        public long[] Timestamp { get; }
        readonly Dictionary<string, int[]> ints;
        readonly Dictionary<string, double[]> doubles;
        readonly Dictionary<string, int[]> codes;
        readonly Dictionary<string, string[]> names;

        public int[] Ints(string name) => ints[name];
        public double[] Doubles(string name) => doubles[name];
        public int[] Codes(string name) => codes[name];
        public string[] Names(string name) => names[name];

        public static WindowTable Concat(List<GroupSlice> slices, string[] columns)
        {
            int total = 0;
            foreach (var slice in slices)
                total += slice.Timestamp.Length;

            var timestamp = new long[total];
            int dest = 0;
            foreach (var slice in slices)
            {
                slice.Timestamp.AsSpan().CopyTo(timestamp.AsSpan(dest));
                dest += slice.Timestamp.Length;
            }

            var ints = new Dictionary<string, int[]>(StringComparer.Ordinal);
            var doubles = new Dictionary<string, double[]>(StringComparer.Ordinal);
            var codes = new Dictionary<string, int[]>(StringComparer.Ordinal);
            var names = new Dictionary<string, string[]>(StringComparer.Ordinal);
            if (slices.Count == 0)
                return new WindowTable(timestamp, ints, doubles, codes, names);

            foreach (string column in columns)
            {
                if (slices[0].Strings.ContainsKey(column) || slices[0].Codes.ContainsKey(column))
                {
                    var table = new CodeTable();
                    var coded = new int[total];
                    dest = 0;
                    foreach (var slice in slices)
                    {
                        if (slice.Codes.TryGetValue(column, out var localCodes))
                        {
                            var localNames = slice.DictionaryNames[column];
                            var remap = new int[localNames.Length];
                            Array.Fill(remap, -1);
                            for (int i = 0; i < localCodes.Length; i++)
                            {
                                int local = localCodes[i];
                                int code = remap[local];
                                if (code < 0)
                                {
                                    code = table.Code(localNames[local]);
                                    remap[local] = code;
                                }

                                coded[dest + i] = code;
                            }
                        }
                        else
                        {
                            var texts = slice.Strings[column];
                            for (int i = 0; i < texts.Length; i++)
                                coded[dest + i] = table.Code(texts[i]);
                        }

                        dest += slice.Timestamp.Length;
                    }

                    codes[column] = coded;
                    names[column] = table.Names;
                }
                else if (slices[0].Doubles.ContainsKey(column))
                {
                    var values = new double[total];
                    dest = 0;
                    foreach (var slice in slices)
                    {
                        slice.Doubles[column].AsSpan().CopyTo(values.AsSpan(dest));
                        dest += slice.Timestamp.Length;
                    }

                    doubles[column] = values;
                }
                else
                {
                    var values = new int[total];
                    dest = 0;
                    foreach (var slice in slices)
                    {
                        slice.Ints[column].AsSpan().CopyTo(values.AsSpan(dest));
                        dest += slice.Timestamp.Length;
                    }

                    ints[column] = values;
                }
            }

            return new WindowTable(timestamp, ints, doubles, codes, names);
        }
    }

    sealed class CodeTable
    {
        readonly Dictionary<string, int> toCode = new(StringComparer.Ordinal);
        readonly List<string> names = [];

        public string[] Names => names.ToArray();

        public int Code(string value)
        {
            if (!toCode.TryGetValue(value, out int code))
            {
                code = names.Count;
                toCode.Add(value, code);
                names.Add(value);
            }

            return code;
        }
    }
}
