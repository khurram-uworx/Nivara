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
