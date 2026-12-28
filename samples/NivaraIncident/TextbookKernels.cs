using System.Numerics.Tensors;

namespace NivaraIncident;

/// <summary>
/// Span kernels for the textbook incident benchmark. Null warmup results are <see cref="double.NaN"/>.
/// Quantile uses Polars' default nearest index, <c>round(q * (n - 1))</c> with half away from zero.
/// Standard deviation is the sample statistic (ddof = 1).
/// </summary>
public static class TextbookKernels
{
    public const int RollingMeanWindow = 60;
    public const int RollingMaxWindow = 10;

    public readonly record struct ServiceAggregate(string Service, long Count, long Errors, double ErrorRate, double AvgDurationMs);

    public readonly record struct RegionAggregate(
        string Region,
        long TotalRequests,
        long ErrorCount,
        double ErrorRate,
        double P50Duration,
        double P95Duration,
        double MaxDurationPercentRank,
        long ErrorRank);

    public readonly record struct SaturationAggregate(
        string Service,
        long InstanceCount,
        double? PeakQueueDepth,
        double P50QueueDepth,
        double P95QueueDepth,
        double P99QueueDepth,
        double? StdDevQueueDepth);

    public static IReadOnlyList<string> Check()
    {
        var failures = new List<string>();
        void Expect(bool ok, string message)
        {
            if (!ok)
                failures.Add(message);
        }

        var means = new double[4];
        RollingMean([2, 4, 1, 3], 3, means);
        Expect(double.IsNaN(means[0]) && double.IsNaN(means[1]), "rolling mean warmup is null");
        Expect(means[2] == 7d / 3d, $"rolling mean at index 2 was {means[2]}");
        Expect(means[3] == 8d / 3d, $"rolling mean at index 3 was {means[3]}");

        double[] sorted = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        Expect(QuantileNearest(sorted, 0.95) == 10, "p95 nearest");
        Expect(QuantileNearest(sorted, 0.50) == 6, "p50 nearest rounds half away from zero");
        Expect(QuantileNearest(sorted, 0) == 1, "quantile 0");
        Expect(QuantileNearest(sorted, 1) == 10, "quantile 1");

        double? std = SampleStdDev([2, 4, 4, 4, 5, 5, 7, 9]);
        Expect(std is not null && Math.Abs(std.Value - Math.Sqrt(32d / 7d)) < 1e-12, "sample stddev");
        Expect(SampleStdDev([7]) is null, "stddev of one value is null");

        int[] peakInput = [1, 9, 2, 3, 4];
        Expect(PeakOfRollingMax(peakInput, 3) == NaiveRollingMaxPeak(peakInput, 3), "peak matches a naive rolling max");
        Expect(PeakOfRollingMax([1, 2], 3) is null, "short rolling max is null");
        Expect(PeakOfRollingMax([8, 1, 1, 1], 3) == 8, "a max inside the first window still counts");

        Expect(PercentRankMax(1) == 0, "single-row percent rank");
        Expect(PercentRankMax(5) == 1, "percent rank max");

        var grouped = GroupByService([1, 0, 1, 0], [200, 500, 503, 200], [10, 30, 50, 20], ["gateway", "orders"]);
        Expect(grouped.Length == 2 && grouped[0].Service == "gateway" && grouped[1].Service == "orders", "grouped sort");
        Expect(grouped[0].Count == 2 && grouped[0].Errors == 1 && grouped[0].ErrorRate == 0.5, "gateway errors");
        Expect(grouped[0].AvgDurationMs == 25, "gateway mean");
        Expect(grouped[1].Count == 2 && grouped[1].Errors == 1, "orders errors");

        var regional = ByRegion([0, 1, 0], [500, 200, 200], [10, 1, 30], ["east", "west"]);
        Expect(regional.Length == 2 && regional[0].Region == "east" && regional[0].ErrorRank == 1, "error rank");
        Expect(regional[0].ErrorRate == 0.5 && regional[0].P50Duration == 30 && regional[0].MaxDurationPercentRank == 1, "east stats");
        Expect(regional[1].Region == "west" && regional[1].ErrorRank == 2 && regional[1].MaxDurationPercentRank == 0, "west stats");

        Expect(TimeSinceDeploySeconds(20_000_000, 10_000_000, true) == 1, "one second since deploy");
        Expect(TimeSinceDeploySeconds(10, 20, true) == -1, "deploy after request");
        Expect(TimeSinceDeploySeconds(10, 0, false) == -1, "missing deploy");
        Expect(ErrorCategory(500) == 2 && ErrorCategory(404) == 1 && ErrorCategory(200) == 0, "categories");

        return failures;
    }

    public static void RollingMean(ReadOnlySpan<int> values, int window, Span<double> destination)
    {
        if (destination.Length != values.Length)
            throw new ArgumentException("Destination length must match values.", nameof(destination));
        if (window < 1)
            throw new ArgumentOutOfRangeException(nameof(window));

        destination.Fill(double.NaN);
        if (values.Length < window)
            return;

        double sum = 0;
        for (int i = 0; i < window; i++)
            sum += values[i];
        destination[window - 1] = sum / window;
        for (int i = window; i < values.Length; i++)
        {
            sum += values[i] - values[i - window];
            destination[i] = sum / window;
        }
    }

    public static double QuantileNearest(ReadOnlySpan<double> sorted, double q)
    {
        if (sorted.Length == 0)
            throw new ArgumentException("Quantile needs at least one value.", nameof(sorted));
        if (q < 0 || q > 1 || double.IsNaN(q))
            throw new ArgumentOutOfRangeException(nameof(q));
        if (sorted.Length == 1)
            return sorted[0];

        double index = q * (sorted.Length - 1);
        int nearest = (int)Math.Round(index, MidpointRounding.AwayFromZero);
        return sorted[nearest];
    }

    public static double? SampleStdDev(ReadOnlySpan<double> values)
    {
        if (values.Length < 2)
            return null;

        double mean = TensorPrimitives.Sum(values) / values.Length;
        double square = 0;
        for (int i = 0; i < values.Length; i++)
        {
            double delta = values[i] - mean;
            square += delta * delta;
        }

        return Math.Sqrt(square / (values.Length - 1));
    }

    /// <summary>
    /// Max of a rolling max whose min-samples equals the window. That equals the series max
    /// once every element sits in some full window, which is true exactly when <c>n &gt;= window</c>.
    /// </summary>
    public static double? PeakOfRollingMax(ReadOnlySpan<int> values, int window)
    {
        if (window < 1)
            throw new ArgumentOutOfRangeException(nameof(window));
        if (values.Length < window)
            return null;

        int peak = int.MinValue;
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] > peak)
                peak = values[i];
        }

        return peak;
    }

    public static double PercentRankMax(int count)
    {
        if (count < 1)
            throw new ArgumentOutOfRangeException(nameof(count));
        return count == 1 ? 0d : 1d;
    }

    public static double TimeSinceDeploySeconds(long requestTicks, long deployTicks, bool found)
    {
        if (!found || deployTicks > requestTicks)
            return -1;
        return (requestTicks - deployTicks) / 10_000_000d;
    }

    public static int ErrorCategory(int status)
        => status >= 500 ? 2 : status >= 400 ? 1 : 0;

    public static ServiceAggregate[] GroupByService(int[] service, int[] status, double[] duration, string[] names)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentNullException.ThrowIfNull(status);
        ArgumentNullException.ThrowIfNull(duration);
        ArgumentNullException.ThrowIfNull(names);
        if (status.Length != service.Length || duration.Length != service.Length)
            throw new ArgumentException("Column lengths must match.");

        int n = service.Length;
        var merged = new Acc[names.Length];
        // Explicit ranges, not Partitioner.Create: the double sums merge in worker order, so the mean is stable across runs.
        if (n > 0)
        {
            int workers = Math.Min(Environment.ProcessorCount, n);
            int chunk = (n + workers - 1) / workers;
            var partials = new Acc[workers][];
            Parallel.For(0, workers, worker =>
            {
                int from = worker * chunk;
                int to = Math.Min(n, from + chunk);
                var local = new Acc[names.Length];
                for (int i = from; i < to; i++)
                {
                    int code = service[i];
                    if ((uint)code >= (uint)names.Length)
                        throw new ArgumentOutOfRangeException(nameof(service), $"Service code {code} is outside 0..{names.Length - 1}.");
                    ref Acc slot = ref local[code];
                    slot.Count++;
                    slot.DurationSum += duration[i];
                    if (status[i] >= 500)
                        slot.Errors++;
                }

                partials[worker] = local;
            });

            for (int worker = 0; worker < workers; worker++)
            {
                var local = partials[worker];
                for (int code = 0; code < names.Length; code++)
                {
                    merged[code].Count += local[code].Count;
                    merged[code].Errors += local[code].Errors;
                    merged[code].DurationSum += local[code].DurationSum;
                }
            }
        }

        var rows = new List<ServiceAggregate>();
        for (int code = 0; code < names.Length; code++)
        {
            if (merged[code].Count == 0)
                continue;
            rows.Add(new ServiceAggregate(
                names[code],
                merged[code].Count,
                merged[code].Errors,
                merged[code].Errors / (double)merged[code].Count,
                merged[code].DurationSum / merged[code].Count));
        }

        rows.Sort(static (left, right) => string.CompareOrdinal(left.Service, right.Service));
        return rows.ToArray();
    }

    public static RegionAggregate[] ByRegion(int[] region, int[] status, double[] duration, string[] names)
    {
        ArgumentNullException.ThrowIfNull(region);
        ArgumentNullException.ThrowIfNull(status);
        ArgumentNullException.ThrowIfNull(duration);
        ArgumentNullException.ThrowIfNull(names);
        if (status.Length != region.Length || duration.Length != region.Length)
            throw new ArgumentException("Column lengths must match.");

        int n = region.Length;
        var counts = new int[names.Length];
        var errors = new long[names.Length];
        for (int i = 0; i < n; i++)
        {
            int code = region[i];
            if ((uint)code >= (uint)names.Length)
                throw new ArgumentOutOfRangeException(nameof(region), $"Region code {code} is outside 0..{names.Length - 1}.");
            counts[code]++;
            if (status[i] >= 500)
                errors[code]++;
        }

        var values = new double[names.Length][];
        var filled = new int[names.Length];
        for (int code = 0; code < names.Length; code++)
            values[code] = new double[counts[code]];
        for (int i = 0; i < n; i++)
        {
            int code = region[i];
            values[code][filled[code]++] = duration[i];
        }

        Parallel.For(0, names.Length, code =>
        {
            if (values[code].Length > 1)
                Array.Sort(values[code]);
        });

        var rows = new List<RegionAggregate>();
        for (int code = 0; code < names.Length; code++)
        {
            if (counts[code] == 0)
                continue;
            double rate = errors[code] / (double)counts[code];
            rows.Add(new RegionAggregate(
                names[code],
                counts[code],
                errors[code],
                rate,
                QuantileNearest(values[code], 0.50),
                QuantileNearest(values[code], 0.95),
                PercentRankMax(counts[code]),
                0));
        }

        rows.Sort(static (left, right) =>
        {
            int byRate = right.ErrorRate.CompareTo(left.ErrorRate);
            return byRate != 0 ? byRate : string.CompareOrdinal(left.Region, right.Region);
        });

        var ranked = new RegionAggregate[rows.Count];
        for (int i = 0; i < rows.Count; i++)
        {
            var row = rows[i];
            ranked[i] = row with { ErrorRank = i + 1 };
        }

        return ranked;
    }

    public static SaturationAggregate[] ByServiceQueue(int[] service, int[] queue, string[] names)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentNullException.ThrowIfNull(queue);
        ArgumentNullException.ThrowIfNull(names);
        if (queue.Length != service.Length)
            throw new ArgumentException("Column lengths must match.");

        int n = service.Length;
        var counts = new int[names.Length];
        for (int i = 0; i < n; i++)
        {
            int code = service[i];
            if ((uint)code >= (uint)names.Length)
                throw new ArgumentOutOfRangeException(nameof(service), $"Service code {code} is outside 0..{names.Length - 1}.");
            counts[code]++;
        }

        var values = new int[names.Length][];
        var filled = new int[names.Length];
        for (int code = 0; code < names.Length; code++)
            values[code] = new int[counts[code]];
        for (int i = 0; i < n; i++)
        {
            int code = service[i];
            values[code][filled[code]++] = queue[i];
        }

        var rows = new List<SaturationAggregate>();
        for (int code = 0; code < names.Length; code++)
        {
            if (counts[code] == 0)
                continue;
            var asDouble = new double[counts[code]];
            for (int i = 0; i < counts[code]; i++)
                asDouble[i] = values[code][i];
            Array.Sort(asDouble);
            rows.Add(new SaturationAggregate(
                names[code],
                counts[code],
                PeakOfRollingMax(values[code], RollingMaxWindow),
                QuantileNearest(asDouble, 0.50),
                QuantileNearest(asDouble, 0.95),
                QuantileNearest(asDouble, 0.99),
                SampleStdDev(asDouble)));
        }

        rows.Sort(static (left, right) => string.CompareOrdinal(left.Service, right.Service));
        return rows.ToArray();
    }

    static int? NaiveRollingMaxPeak(ReadOnlySpan<int> values, int window)
    {
        if (values.Length < window)
            return null;
        int peak = int.MinValue;
        for (int end = window - 1; end < values.Length; end++)
        {
            int windowMax = int.MinValue;
            for (int i = end - window + 1; i <= end; i++)
            {
                if (values[i] > windowMax)
                    windowMax = values[i];
            }

            if (windowMax > peak)
                peak = windowMax;
        }

        return peak;
    }

    struct Acc
    {
        public long Count;
        public long Errors;
        public double DurationSum;
    }
}
