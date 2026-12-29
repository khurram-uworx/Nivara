using Nivara.IO;
using Nivara.Samples.Incident;
using NivaraIncident;
using NUnit.Framework;

namespace Nivara.Tests.Incident;

[TestFixture]
public class TextbookBenchmarkTests
{
    [Test]
    public void Check_SyntheticKernels_MatchPinnedFormulas()
    {
        var failures = TextbookKernels.Check();
        Assert.That(failures, Is.Empty);
    }

    [Test]
    public void QuantileNearest_HalfIndex_RoundsAwayFromZero()
    {
        double[] sorted = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        Assert.That(TextbookKernels.QuantileNearest(sorted, 0.50), Is.EqualTo(6));
    }

    [Test]
    public void PeakOfRollingMax_MaxInWarmup_EqualsSeriesMax()
    {
        Assert.That(TextbookKernels.PeakOfRollingMax([8, 1, 1, 1], 3), Is.EqualTo(8));
        Assert.That(TextbookKernels.PeakOfRollingMax([1, 2], 10), Is.Null);
    }

    [Test]
    public async Task Grouped_GeneratedScenarioA_MatchesCsvOracle()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"textbook-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            DatasetGenerator.GenerateFromRecordCount(dir, "A", 2_000);
            var scenario = Scenarios.A;
            long rows = await TextbookBenchmark.CountFilteredRequestsAsync(dir, scenario);
            var expected = ReadCsv(Path.Combine(dir, "requests.csv"), scenario);
            Assert.That(rows, Is.EqualTo(expected.Count));

            var grouped = await TextbookBenchmark.GroupedAsync(dir, scenario);
            var byService = expected.GroupBy(row => row.Service).OrderBy(group => group.Key, StringComparer.Ordinal).ToArray();
            Assert.That(grouped.Select(row => row.Service), Is.EqualTo(byService.Select(group => group.Key)));
            for (int i = 0; i < grouped.Length; i++)
            {
                long errors = byService[i].LongCount(row => row.Status >= 500);
                Assert.That(grouped[i].Count, Is.EqualTo(byService[i].LongCount()));
                Assert.That(grouped[i].Errors, Is.EqualTo(errors));
                Assert.That(grouped[i].ErrorRate, Is.EqualTo(errors / (double)byService[i].LongCount()));
            }
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, true);
        }
    }

    [Test]
    public async Task Grouped_DictionaryAndPlainRequests_ProduceSameAggregates()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"textbook-dict-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var scenario = Scenarios.A;
            const int count = 2000;
            var timestamps = new long[count];
            var services = new string[count];
            var statuses = new int[count];
            var durations = new double[count];
            for (int i = 0; i < count; i++)
            {
                timestamps[i] = scenario.IncidentStart.Ticks + i * 1000L;
                services[i] = $"service-{i % 4}";
                statuses[i] = i % 3 == 0 ? 503 : 200;
                durations[i] = i % 17;
            }

            using var frame = NivaraFrame.Create(
                ("Timestamp", NivaraColumn.Create(timestamps)),
                ("Service", NivaraColumn.Create(services)),
                ("StatusCode", NivaraColumn.Create(statuses)),
                ("DurationMs", NivaraColumn.Create(durations)));

            NivaraParquetWriter.WriteParquet(frame, Path.Combine(dir, "requests.parquet"), ParquetWriteOptions.Default);
            var plain = await TextbookBenchmark.GroupedAsync(dir, scenario);

            NivaraParquetWriter.WriteParquet(frame, Path.Combine(dir, "requests.parquet"), ParquetWriteOptions.Default.WithDictionaryEncoding());
            var dictionary = await TextbookBenchmark.GroupedAsync(dir, scenario);

            Assert.That(dictionary.Length, Is.EqualTo(4));
            Assert.That(dictionary.Select(row => row.Service), Is.EqualTo(plain.Select(row => row.Service)));
            for (int i = 0; i < dictionary.Length; i++)
            {
                Assert.That(dictionary[i].Count, Is.EqualTo(plain[i].Count));
                Assert.That(dictionary[i].Errors, Is.EqualTo(plain[i].Errors));
                Assert.That(dictionary[i].ErrorRate, Is.EqualTo(plain[i].ErrorRate));
                Assert.That(dictionary[i].AvgDurationMs, Is.EqualTo(plain[i].AvgDurationMs));
            }
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, true);
        }
    }

    static List<(string Service, int Status)> ReadCsv(string path, IncidentScenario scenario)
    {
        var rows = new List<(string Service, int Status)>();
        foreach (string line in File.ReadLines(path).Skip(1))
        {
            string[] parts = line.Split(',');
            var timestamp = DateTimeOffset.Parse(parts[0]);
            if (timestamp.Ticks < scenario.IncidentStart.Ticks || timestamp.Ticks > scenario.IncidentEnd.Ticks)
                continue;
            rows.Add((parts[1], int.Parse(parts[4])));
        }

        return rows;
    }
}
