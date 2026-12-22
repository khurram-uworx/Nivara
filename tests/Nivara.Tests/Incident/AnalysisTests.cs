using Nivara.Expressions;
using Nivara.IO;
using Nivara.Samples.Incident;
using NUnit.Framework;

namespace Nivara.Tests.Incident;

[TestFixture]
public class AnalysisTests
{
    const int TotalRecords = 10_000;

    string tempDir = null!;

    [OneTimeSetUp]
    public void OneTimeSetUp()
    {
        tempDir = Path.Combine(Path.GetTempPath(), $"inc-analysis-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        foreach (var sid in new[] { "A", "B", "C", "D" })
        {
            var dir = Path.Combine(tempDir, sid);
            Directory.CreateDirectory(dir);
            DatasetGenerator.GenerateFromRecordCount(dir, sid, TotalRecords);
        }
    }

    [OneTimeTearDown]
    public void OneTimeTearDown()
    {
        if (tempDir is not null && Directory.Exists(tempDir))
            Directory.Delete(tempDir, true);
    }

    [TestCase("A")]
    [TestCase("B")]
    [TestCase("C")]
    [TestCase("D")]
    public void DegradationOrdering_NonEmptyResults(string sid)
    {
        var dir = Path.Combine(tempDir, sid);
        var scenario = Scenarios.Get(sid);
        using var qf = Analysis.AnalyzeDegradationOrdering(dir, scenario);
        using var frame = qf.Collect();
        Assert.That(frame.RowCount, Is.GreaterThan(0));
    }

    [TestCase("A")]
    [TestCase("B")]
    [TestCase("C")]
    [TestCase("D")]
    public void DeploymentCorrelation_NonEmptyResults(string sid)
    {
        var dir = Path.Combine(tempDir, sid);
        var scenario = Scenarios.Get(sid);
        using var frame = Analysis.AnalyzeDeploymentCorrelation(dir, scenario);
        Assert.That(frame.RowCount, Is.GreaterThan(0));
    }

    [Test]
    public void ScenarioC_SaturationOrdering_ShowsAffectedServices()
    {
        var dir = Path.Combine(tempDir, "C");
        var scenario = Scenarios.Get("C");
        using var frame = Analysis.AnalyzeSaturationOrdering(dir, scenario);
        Assert.That(frame.RowCount, Is.GreaterThan(0));

        var serviceCol = frame.GetColumn<string>("Service");
        var services = new HashSet<string>();
        for (int i = 0; i < frame.RowCount; i++)
            services.Add((string)serviceCol.GetValue(i)!);

        Assert.That(services, Does.Contain("gateway"));
        Assert.That(services, Does.Contain("orders"));
        Assert.That(services, Does.Contain("payments"));
    }

    [TestCase("A")]
    [TestCase("B")]
    [TestCase("D")]
    public void SaturationOrdering_NonEmptyResults(string sid)
    {
        var dir = Path.Combine(tempDir, sid);
        var scenario = Scenarios.Get(sid);
        using var frame = Analysis.AnalyzeSaturationOrdering(dir, scenario);
        Assert.That(frame.RowCount, Is.GreaterThan(0));
    }

    [TestCase("A")]
    [TestCase("B")]
    [TestCase("C")]
    [TestCase("D")]
    public void RegionalPartitioning_NonEmptyResults(string sid)
    {
        var dir = Path.Combine(tempDir, sid);
        var scenario = Scenarios.Get(sid);
        using var frame = Analysis.AnalyzeRegionalPartitioning(dir, scenario);
        Assert.That(frame.RowCount, Is.GreaterThan(0));
    }

    [TestCase("A")]
    [TestCase("B")]
    [TestCase("C")]
    [TestCase("D")]
    public void GroupedAggregation_NonEmptyResults(string sid)
    {
        var dir = Path.Combine(tempDir, sid);
        var scenario = Scenarios.Get(sid);
        using var frame = Analysis.AnalyzeGroupedAggregation(dir, scenario);
        Assert.That(frame.RowCount, Is.GreaterThan(0));
    }

    [Test]
    public void DegradationOrdering_Determinism()
    {
        var dir = Path.Combine(tempDir, "A");
        var scenario = Scenarios.Get("A");

        using var qf1 = Analysis.AnalyzeDegradationOrdering(dir, scenario);
        using var frame1 = qf1.Collect();
        using var qf2 = Analysis.AnalyzeDegradationOrdering(dir, scenario);
        using var frame2 = qf2.Collect();

        Assert.That(frame2.RowCount, Is.EqualTo(frame1.RowCount));
    }

    [Test]
    public void Diagnostics_ReturnsValidData()
    {
        var dir = Path.Combine(tempDir, "A");
        var scenario = Scenarios.Get("A");
        using var qf = Analysis.AnalyzeDegradationOrdering(dir, scenario);
        using var frame = qf.Collect();
        var diag = qf.GetExecutionDiagnostics();
        Assert.That(diag, Is.Not.Null);
        Assert.That(diag!.RowsRead, Is.GreaterThan(0));
        Assert.That(diag.TotalExecutionTime, Is.GreaterThan(TimeSpan.Zero));
    }

    [Test]
    public void ScenarioA_DegradationOrdering_OrdersFirst()
    {
        var dir = Path.Combine(tempDir, "A");
        var scenario = Scenarios.Get("A");
        using var qf = Analysis.AnalyzeDegradationOrdering(dir, scenario);
        using var frame = qf.Collect();

        var serviceCol = frame.GetColumn<string>("Service");
        var services = new HashSet<string>();
        for (int i = 0; i < frame.RowCount; i++)
            services.Add((string)serviceCol.GetValue(i)!);

        Assert.That(services, Does.Contain("orders"));
        Assert.That(services, Does.Contain("checkout"));
        Assert.That(services, Does.Contain("payments"));
        Assert.That(services, Does.Contain("gateway"));
    }

    [Test]
    public void ScenarioB_DeploymentCorrelation_DeployAtMinute17()
    {
        var dir = Path.Combine(tempDir, "B");
        var scenario = Scenarios.Get("B");

        var deployFrame = NivaraParquetReader.ReadParquet(Path.Combine(dir, "deployments.parquet"));
        var deployTsCol = deployFrame.GetColumn<long>("Timestamp");
        var deploySvcCol = deployFrame.GetColumn<string>("Service");

        long firstDeployTs = (long)deployTsCol.GetValue(0)!;
        string firstDeploySvc = (string)deploySvcCol.GetValue(0)!;

        Assert.That(firstDeploySvc, Is.EqualTo("orders"));
        Assert.That(firstDeployTs, Is.EqualTo(scenario.Events[0].Timestamp.Ticks));

        deployFrame.Dispose();
    }

    [Test]
    public void ScenarioD_RegionalPartitioning_ApSouth1Present()
    {
        var dir = Path.Combine(tempDir, "D");
        var scenario = Scenarios.Get("D");
        using var frame = Analysis.AnalyzeRegionalPartitioning(dir, scenario);

        var regionCol = frame.GetColumn<string>("Region");
        var regions = new HashSet<string>();
        for (int i = 0; i < frame.RowCount; i++)
            regions.Add((string)regionCol.GetValue(i)!);

        Assert.That(regions, Does.Contain("ap-south-1"));
    }

    [Test]
    public void TypedLinqGroupedAggregation_AgreesWithTheHandRolledAggregation()
    {
        var dir = Path.Combine(tempDir, "A");
        var scenario = Scenarios.Get("A");

        using var typed = Analysis.AnalyzeGroupedAggregationWithTypedLinq(dir, scenario);
        using var handRolled = Analysis.AnalyzeGroupedAggregation(dir, scenario);

        // Both group the incident window by Service and report per-service totals, so the two must
        // agree exactly on the shared columns. This is the only assertion on the results of the
        // method #499 is named after; everything else about it checks that it runs.
        // Compared by service key, not row position: the hand-rolled analysis sorts service names
        // explicitly, while the typed LINQ GroupBy emits groups in first-seen order. Row i is a
        // different service on each side, which is why this compares through a lookup.
        var typedByService = IndexByService(typed, "TotalRequests", "AvgDuration");
        var handByService = IndexByService(handRolled, "TotalRequests", "AvgDurationMs");

        Assert.Multiple(() =>
        {
            Assert.That(typed.RowCount, Is.EqualTo(handRolled.RowCount),
                "both analyses group by Service, so they should produce the same number of groups");
            Assert.That(typedByService.Keys, Is.EquivalentTo(handByService.Keys),
                "both analyses should group over the same set of services");

            foreach (var (service, (typedTotal, typedAvg)) in typedByService)
            {
                if (!handByService.TryGetValue(service, out var hand))
                {
                    Assert.Fail($"service '{service}' is missing from the hand-rolled result");
                    continue;
                }

                Assert.Multiple(() =>
                {
                    Assert.That(typedTotal, Is.EqualTo(hand.Total),
                        $"TotalRequests disagrees for service '{service}'");
                    Assert.That(typedAvg, Is.EqualTo(hand.Avg).Within(1e-9),
                        $"AvgDuration disagrees for service '{service}'");
                });
            }
        });
    }

    static Dictionary<string, (long Total, double Avg)> IndexByService(
        NivaraFrame frame, string totalColumn, string avgColumn)
    {
        var service = frame.GetColumn<string>("Service");
        var avg = frame.GetColumn<double>(avgColumn);

        // TotalRequests is Int32 in the hand-rolled result and Int64 in the typed LINQ one, because
        // g.Count() over the grouped query widens. Reading it as IColumn and switching on the
        // runtime value keeps this test from encoding which spelling each pipeline happened to
        // choose -- the widened-vs-narrow distinction is a shape detail, not a result.
        var total = frame.GetColumn(totalColumn);

        var index = new Dictionary<string, (long, double)>(StringComparer.Ordinal);
        for (int i = 0; i < frame.RowCount; i++)
        {
            object? cell = total.GetValue(i);
            long count = cell switch { int narrow => narrow, long wide => wide, _ => throw new InvalidOperationException($"unexpected {cell?.GetType()} in {totalColumn}") };
            index[(string)service.GetValue(i)!] = (count, (double)avg.GetValue(i)!);
        }

        return index;
    }

    [Test]
    public void TypedLinqGroupedAggregation_TotalsMatchTheIncidentWindow()
    {
        var dir = Path.Combine(tempDir, "A");
        var scenario = Scenarios.Get("A");

        using var typed = Analysis.AnalyzeGroupedAggregationWithTypedLinq(dir, scenario);
        var typedTotal = typed.GetColumn<long>("TotalRequests");

        // Cross-check the group sums against the incident window read directly, so a pipeline that
        // silently filtered rows away could not still agree with itself. WindowByTime is not
        // involved here, so the two counts must be identical.
        int expected;
        using (var query = Ingestion.LoadParquet(Path.Combine(dir, "requests.parquet"))
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(scenario.IncidentStart.Ticks))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(scenario.IncidentEnd.Ticks)))
        using (var frame = query.Collect())
        {
            expected = frame.RowCount;
        }

        long summed = 0;
        for (int i = 0; i < typed.RowCount; i++)
            summed += (long)typedTotal.GetValue(i)!;

        Assert.That(expected, Is.GreaterThan(0), "the incident window should contain rows");
        Assert.That(summed, Is.EqualTo(expected),
            "group totals should add up to the rows in the incident window");
    }

    [Test]
    public void ParquetCsvConvergence_SameAnalysisSameResults()
    {
        var dir = Path.Combine(tempDir, "A");

        using var pqQf = Ingestion.LoadParquet(Path.Combine(dir, "requests.parquet"));
        using var pqFrame = pqQf.Collect();

        using var csvQf = Ingestion.LoadCsv(Path.Combine(dir, "requests.csv"));
        using var csvFrame = csvQf.Collect();

        Assert.That(csvFrame.RowCount, Is.EqualTo(pqFrame.RowCount));
    }

    [Test]
    public void ReplayConvergence_MaterializeThenReAnalyze_SameResults()
    {
        var dir = Path.Combine(tempDir, "A");
        var scenario = Scenarios.Get("A");

        using var qf = Analysis.AnalyzeDegradationOrdering(dir, scenario);
        using var frame = qf.Collect();

        var serviceCol = frame.GetColumn<string>("Service");
        var services = new HashSet<string>();
        for (int i = 0; i < frame.RowCount; i++)
            services.Add((string)serviceCol.GetValue(i)!);

        using var qf2 = Analysis.AnalyzeDegradationOrdering(dir, scenario);
        using var frame2 = qf2.Collect();
        Assert.That(frame2.RowCount, Is.EqualTo(frame.RowCount));

        var serviceCol2 = frame2.GetColumn<string>("Service");
        var services2 = new HashSet<string>();
        for (int i = 0; i < frame2.RowCount; i++)
            services2.Add((string)serviceCol2.GetValue(i)!);

        Assert.That(services2, Is.EquivalentTo(services));
    }

    [Test]
    public void DeploymentCorrelation_B_HasDeploymentColumns()
    {
        var dir = Path.Combine(tempDir, "B");
        var scenario = Scenarios.Get("B");
        using var frame = Analysis.AnalyzeDeploymentCorrelation(dir, scenario);

        Assert.That(frame.ColumnNames, Does.Contain("DeploymentVersion"));
        Assert.That(frame.ColumnNames, Does.Contain("TimeSinceDeploySec"));
        Assert.That(frame.ColumnNames, Does.Contain("ErrorCategory"));

        var versionCol = frame.GetColumn<string>("DeploymentVersion");
        int nonEmptyVersions = 0;
        for (int i = 0; i < frame.RowCount; i++)
        {
            var v = (string)versionCol.GetValue(i)!;
            if (!string.IsNullOrEmpty(v)) nonEmptyVersions++;
        }
        Assert.That(nonEmptyVersions, Is.GreaterThan(0));
    }

    [Test]
    public void DeploymentCorrelation_B_ErrorCategoriesAreValid()
    {
        var dir = Path.Combine(tempDir, "B");
        var scenario = Scenarios.Get("B");
        using var frame = Analysis.AnalyzeDeploymentCorrelation(dir, scenario);

        var categoryCol = frame.GetColumn<string>("ErrorCategory");
        var categories = new HashSet<string>();
        for (int i = 0; i < frame.RowCount; i++)
            categories.Add((string)categoryCol.GetValue(i)!);

        Assert.That(categories, Does.Contain("server_error"));
        Assert.That(categories, Does.Contain("success"));
    }

    [Test]
    public void DeploymentCorrelation_Determinism()
    {
        var dir = Path.Combine(tempDir, "B");
        var scenario = Scenarios.Get("B");
        using var frame1 = Analysis.AnalyzeDeploymentCorrelation(dir, scenario);
        using var frame2 = Analysis.AnalyzeDeploymentCorrelation(dir, scenario);
        Assert.That(frame2.RowCount, Is.EqualTo(frame1.RowCount));
    }

    [Test]
    public void SaturationOrdering_C_HasQuantileAndPeakColumns()
    {
        var dir = Path.Combine(tempDir, "C");
        var scenario = Scenarios.Get("C");
        using var frame = Analysis.AnalyzeSaturationOrdering(dir, scenario);

        Assert.That(frame.ColumnNames, Does.Contain("PeakQueueDepth"));
        Assert.That(frame.ColumnNames, Does.Contain("P50QueueDepth"));
        Assert.That(frame.ColumnNames, Does.Contain("P95QueueDepth"));
        Assert.That(frame.ColumnNames, Does.Contain("P99QueueDepth"));
        Assert.That(frame.ColumnNames, Does.Contain("StdDevQueueDepth"));

        var peakCol = frame.GetColumn<int>("PeakQueueDepth");
        var p50Col = frame.GetColumn<double>("P50QueueDepth");
        var p95Col = frame.GetColumn<double>("P95QueueDepth");
        var p99Col = frame.GetColumn<double>("P99QueueDepth");

        for (int i = 0; i < frame.RowCount; i++)
        {
            var peak = (int)peakCol.GetValue(i)!;
            var p50 = (double)p50Col.GetValue(i)!;
            var p95 = (double)p95Col.GetValue(i)!;
            var p99 = (double)p99Col.GetValue(i)!;
            Assert.That(peak, Is.GreaterThanOrEqualTo(0),
                $"PeakQueueDepth ({peak}) should be >= 0 at row {i}");
            Assert.That(p95, Is.GreaterThanOrEqualTo(p50),
                $"P95 ({p95}) should be >= P50 ({p50}) at row {i}");
            Assert.That(p99, Is.GreaterThanOrEqualTo(p95),
                $"P99 ({p99}) should be >= P95 ({p95}) at row {i}");
        }
    }

    [Test]
    public void SaturationOrdering_Determinism()
    {
        var dir = Path.Combine(tempDir, "C");
        var scenario = Scenarios.Get("C");
        using var frame1 = Analysis.AnalyzeSaturationOrdering(dir, scenario);
        using var frame2 = Analysis.AnalyzeSaturationOrdering(dir, scenario);
        Assert.That(frame2.RowCount, Is.EqualTo(frame1.RowCount));
    }

    [Test]
    public void RegionalPartitioning_D_HasErrorRateRankAndPercentRank()
    {
        var dir = Path.Combine(tempDir, "D");
        var scenario = Scenarios.Get("D");
        using var frame = Analysis.AnalyzeRegionalPartitioning(dir, scenario);

        Assert.That(frame.ColumnNames, Does.Contain("ErrorRate"));
        Assert.That(frame.ColumnNames, Does.Contain("ErrorRank"));
        Assert.That(frame.ColumnNames, Does.Contain("MaxDurationPercentRank"));
        Assert.That(frame.ColumnNames, Does.Contain("P50Duration"));
        Assert.That(frame.ColumnNames, Does.Contain("P95Duration"));

        var errorRateCol = frame.GetColumn<double>("ErrorRate");
        var rankCol = frame.GetColumn<long>("ErrorRank");
        var pctRankCol = frame.GetColumn<double>("MaxDurationPercentRank");

        for (int i = 0; i < frame.RowCount; i++)
        {
            var rate = (double)errorRateCol.GetValue(i)!;
            Assert.That(rate, Is.GreaterThanOrEqualTo(0.0).And.LessThanOrEqualTo(1.0),
                $"ErrorRate out of range at row {i}");
            var rank = (long)rankCol.GetValue(i)!;
            Assert.That(rank, Is.GreaterThan(0),
                $"ErrorRank should be positive at row {i}");
            var pctRank = (double)pctRankCol.GetValue(i)!;
            Assert.That(pctRank, Is.GreaterThanOrEqualTo(0.0).And.LessThanOrEqualTo(1.0),
                $"MaxDurationPercentRank out of range at row {i}");
        }
    }

    [Test]
    public void RegionalPartitioning_Determinism()
    {
        var dir = Path.Combine(tempDir, "D");
        var scenario = Scenarios.Get("D");
        using var frame1 = Analysis.AnalyzeRegionalPartitioning(dir, scenario);
        using var frame2 = Analysis.AnalyzeRegionalPartitioning(dir, scenario);
        Assert.That(frame2.RowCount, Is.EqualTo(frame1.RowCount));
    }

    [Test]
    public void ComposeDegradationOrderingResult_MapsValidMaskAndShiftedPrev()
    {
        var services = new[] { "api", "api", "web", "web" };
        var endpoints = new[] { "/a", "/a", "/b", "/b" };
        var timestamps = new[] { 100L, 200L, 300L, 400L };
        var statusCodes = new[] { 500, 200, 500, 200 };
        var means = new[] { 0f, 0.25f, 0.5f, 0f };
        var valid = new[] { false, true, true, false };

        using var frame = Analysis.ComposeDegradationOrderingResult(services, endpoints, timestamps, statusCodes, means, valid);

        Assert.That(frame.RowCount, Is.EqualTo(4));
        Assert.That(frame.ColumnNames, Is.EqualTo(new[] { "Service", "Endpoint", "Timestamp", "StatusCode", "ErrorRate", "PrevErrorRate" }));

        var serviceCol = frame.GetColumn<string>("Service");
        var endpointCol = frame.GetColumn<string>("Endpoint");
        var timestampCol = frame.GetColumn<long>("Timestamp");
        var statusCol = frame.GetColumn<int>("StatusCode");
        var errorCol = frame.GetColumn<double>("ErrorRate");
        var prevCol = frame.GetColumn<double>("PrevErrorRate");

        for (int i = 0; i < frame.RowCount; i++)
        {
            Assert.That((string)serviceCol.GetValue(i)!, Is.EqualTo(services[i]), $"Service[{i}]");
            Assert.That((string)endpointCol.GetValue(i)!, Is.EqualTo(endpoints[i]), $"Endpoint[{i}]");
            Assert.That((long)timestampCol.GetValue(i)!, Is.EqualTo(timestamps[i]), $"Timestamp[{i}]");
            Assert.That((int)statusCol.GetValue(i)!, Is.EqualTo(statusCodes[i]), $"StatusCode[{i}]");
        }

        Assert.Multiple(() =>
        {
            Assert.That(errorCol.IsNull(0), Is.True, "row 0 ErrorRate");
            Assert.That(prevCol.IsNull(0), Is.True, "row 0 PrevErrorRate");

            Assert.That(errorCol.IsNull(1), Is.False, "row 1 ErrorRate null");
            Assert.That(errorCol[1], Is.EqualTo(0.25d).Within(1e-6), "row 1 ErrorRate");
            Assert.That(prevCol.IsNull(1), Is.True, "row 1 PrevErrorRate (prev was invalid)");

            Assert.That(errorCol.IsNull(2), Is.False, "row 2 ErrorRate null");
            Assert.That(errorCol[2], Is.EqualTo(0.5d).Within(1e-6), "row 2 ErrorRate");
            Assert.That(prevCol.IsNull(2), Is.False, "row 2 PrevErrorRate null");
            Assert.That(prevCol[2], Is.EqualTo(0.25d).Within(1e-6), "row 2 PrevErrorRate");

            Assert.That(errorCol.IsNull(3), Is.True, "row 3 ErrorRate (invalid resets current)");
            Assert.That(prevCol.IsNull(3), Is.False, "row 3 PrevErrorRate null");
            Assert.That(prevCol[3], Is.EqualTo(0.5d).Within(1e-6), "row 3 PrevErrorRate carries last valid");
        });
    }

    [Test]
    public void ComposeSaturationOrderingResult_MapsRollingMaxAndAggregatesDeterministically()
    {
        var timestamps = new[] { 100L, 200L, 300L, 400L };
        var services = new[] { "api", "web", "api", "web" };
        var instanceIds = new[] { "i1", "i2", "i1", "i2" };
        var regions = new[] { "us", "eu", "us", "eu" };
        var activeRequests = new[] { 1, 2, 3, 4 };
        var queueDepths = new[] { 10, 5, 30, 7 };

        var byService = new Dictionary<string, List<int>>(StringComparer.Ordinal)
        {
            ["api"] = new List<int> { 0, 2 },
            ["web"] = new List<int> { 1, 3 }
        };
        var rollingMaxByService = new Dictionary<string, (float[] Maxes, bool[] Valid)>(StringComparer.Ordinal)
        {
            ["api"] = (new[] { 12f, 30f }, new[] { true, true }),
            ["web"] = (new[] { 0f, 9f }, new[] { false, true })
        };

        var peakOut = Analysis.MapRollingMaxPeakQueueDepth(queueDepths, byService, rollingMaxByService);

        Assert.That(peakOut, Is.EqualTo(new[] { 12, 5, 30, 9 }), "invalid rolling-max window falls back to raw queue depth");

        using var frame = Analysis.AggregateSaturationOrderingResult(
            timestamps, services, instanceIds, regions, activeRequests, queueDepths, peakOut);

        Assert.That(frame.RowCount, Is.EqualTo(2));

        var serviceCol = frame.GetColumn<string>("Service");
        var countCol = frame.GetColumn<long>("InstanceCount");
        var peakCol = frame.GetColumn<int>("PeakQueueDepth");
        var p50Col = frame.GetColumn<double>("P50QueueDepth");
        var p95Col = frame.GetColumn<double>("P95QueueDepth");
        var p99Col = frame.GetColumn<double>("P99QueueDepth");
        var stdCol = frame.GetColumn<double>("StdDevQueueDepth");

        var bySvc = new Dictionary<string, (long Count, int Peak, double P50, double P95, double P99, double StdDev)>(StringComparer.Ordinal);
        for (int i = 0; i < frame.RowCount; i++)
        {
            bySvc[(string)serviceCol.GetValue(i)!] = (
                (long)countCol.GetValue(i)!,
                (int)peakCol.GetValue(i)!,
                (double)p50Col.GetValue(i)!,
                (double)p95Col.GetValue(i)!,
                (double)p99Col.GetValue(i)!,
                (double)stdCol.GetValue(i)!);
        }

        Assert.That(bySvc.Keys, Is.EquivalentTo(new[] { "api", "web" }));

        Assert.Multiple(() =>
        {
            Assert.That(bySvc["api"].Count, Is.EqualTo(2));
            Assert.That(bySvc["api"].Peak, Is.EqualTo(30));
            Assert.That(bySvc["api"].P50, Is.EqualTo(20.0).Within(1e-9));
            Assert.That(bySvc["api"].P95, Is.EqualTo(29.0).Within(1e-9));
            Assert.That(bySvc["api"].P99, Is.EqualTo(29.8).Within(1e-9));
            Assert.That(bySvc["api"].StdDev, Is.EqualTo(10.0).Within(1e-9));

            Assert.That(bySvc["web"].Count, Is.EqualTo(2));
            Assert.That(bySvc["web"].Peak, Is.EqualTo(9));
            Assert.That(bySvc["web"].P50, Is.EqualTo(6.0).Within(1e-9));
            Assert.That(bySvc["web"].P95, Is.EqualTo(6.9).Within(1e-9));
            Assert.That(bySvc["web"].P99, Is.EqualTo(6.98).Within(1e-9));
            Assert.That(bySvc["web"].StdDev, Is.EqualTo(1.0).Within(1e-9));
        });
    }

    [Test]
    public void GroupRowIndicesByService_GroupsIndicesInEncounterOrder()
    {
        var serviceNames = new[] { "api", "web", "api", "db", "web" };

        var byService = Analysis.GroupRowIndicesByService(serviceNames);

        Assert.That(byService.Keys, Is.EqualTo(new[] { "api", "web", "db" }));
        Assert.That(byService["api"], Is.EqualTo(new[] { 0, 2 }));
        Assert.That(byService["web"], Is.EqualTo(new[] { 1, 4 }));
        Assert.That(byService["db"], Is.EqualTo(new[] { 3 }));
    }

    [Test]
    public void CreateEmptyGroupedAggregationMultiStatResult_HasExpectedSchema()
    {
        using var frame = Analysis.CreateEmptyGroupedAggregationMultiStatResult();

        Assert.That(frame.RowCount, Is.EqualTo(0));
        Assert.That(frame.ColumnNames, Is.EqualTo(new[] { "Service", "Count", "Errors", "SumDurationMs", "SumSqDurationMs", "MinDurationMs", "MaxDurationMs" }));
    }

    [Test]
    public void ComposeGroupedAggregationMultiStatResult_OrdersByServiceAndProjectsKernelOutputs()
    {
        var serviceToId = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["web"] = 0,
            ["api"] = 1
        };

        var counts = new[] { 10, 20 };
        var errors = new[] { 1, 2 };
        var sums = new[] { 100f, 200f };
        var sumsq = new[] { 1000f, 4000f };
        var mins = new[] { 1f, 2f };
        var maxs = new[] { 50f, 60f };

        using var frame = Analysis.ComposeGroupedAggregationMultiStatResult(serviceToId, counts, errors, sums, sumsq, mins, maxs);

        Assert.That(frame.RowCount, Is.EqualTo(2));
        Assert.That(frame.ColumnNames, Is.EqualTo(new[] { "Service", "Count", "Errors", "SumDurationMs", "SumSqDurationMs", "MinDurationMs", "MaxDurationMs" }));

        var serviceCol = frame.GetColumn<string>("Service");
        var countCol = frame.GetColumn<int>("Count");
        var errorsCol = frame.GetColumn<int>("Errors");
        var sumsCol = frame.GetColumn<float>("SumDurationMs");
        var sumsqCol = frame.GetColumn<float>("SumSqDurationMs");
        var minsCol = frame.GetColumn<float>("MinDurationMs");
        var maxsCol = frame.GetColumn<float>("MaxDurationMs");

        Assert.Multiple(() =>
        {
            Assert.That((string)serviceCol.GetValue(0)!, Is.EqualTo("api"));
            Assert.That((int)countCol.GetValue(0)!, Is.EqualTo(20));
            Assert.That((int)errorsCol.GetValue(0)!, Is.EqualTo(2));
            Assert.That((float)sumsCol.GetValue(0)!, Is.EqualTo(200f));
            Assert.That((float)sumsqCol.GetValue(0)!, Is.EqualTo(4000f));
            Assert.That((float)minsCol.GetValue(0)!, Is.EqualTo(2f));
            Assert.That((float)maxsCol.GetValue(0)!, Is.EqualTo(60f));

            Assert.That((string)serviceCol.GetValue(1)!, Is.EqualTo("web"));
            Assert.That((int)countCol.GetValue(1)!, Is.EqualTo(10));
            Assert.That((int)errorsCol.GetValue(1)!, Is.EqualTo(1));
            Assert.That((float)sumsCol.GetValue(1)!, Is.EqualTo(100f));
            Assert.That((float)sumsqCol.GetValue(1)!, Is.EqualTo(1000f));
            Assert.That((float)minsCol.GetValue(1)!, Is.EqualTo(1f));
            Assert.That((float)maxsCol.GetValue(1)!, Is.EqualTo(50f));
        });
    }
}
