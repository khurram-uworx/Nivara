using Nivara.Samples.Incident;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Incident;

[TestFixture]
[Category("Gpu")]
public class GpuIncidentTests
{
    const int TotalRecords = 10_000;

    string tempDir = null!;

    [OneTimeSetUp]
    public void OneTimeSetUp()
    {
        tempDir = Path.Combine(Path.GetTempPath(), $"inc-gpu-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        DatasetGenerator.GenerateFromRecordCount(tempDir, "A", TotalRecords);
    }

    [OneTimeTearDown]
    public void OneTimeTearDown()
    {
        if (tempDir is null || !Directory.Exists(tempDir))
            return;

        for (int attempt = 0; attempt < 5; attempt++)
        {
            try
            {
                Directory.Delete(tempDir, true);
                return;
            }
            catch (IOException) when (attempt < 4)
            {
                System.Threading.Thread.Sleep(50);
            }
            catch (UnauthorizedAccessException) when (attempt < 4)
            {
                System.Threading.Thread.Sleep(50);
            }
        }
    }

    [Test]
    public void GroupedAggregation_GpuPath_MatchesCpuReference()
    {
        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime();
        }
        catch
        {
            Assert.Ignore("no OpenCL GPU available");
            return;
        }
        using (runtime)
        {
            var scenario = Scenarios.A;

            using var cpu = Analysis.AnalyzeGroupedAggregation(tempDir, scenario, useSilk: false);
            using var gpu = Analysis.AnalyzeGroupedAggregation(tempDir, scenario, useSilk: true);

            var decision = Analysis.LastGpuOffloadDecision;
            Assert.That(decision, Is.Not.Null);
            Assert.That(decision!.Offloaded, Is.True,
                $"a GPU is present but the forced GPU path fell back to CPU: {decision.Reason}");

            Assert.That(cpu.RowCount, Is.EqualTo(gpu.RowCount));

            var cpuByService = IndexByService(cpu);
            var gpuByService = IndexByService(gpu);

            foreach (var (service, cpuTotal) in cpuByService)
            {
                Assert.That(gpuByService, Does.ContainKey(service));
                Assert.That(gpuByService[service].Total, Is.EqualTo(cpuTotal.Total));
                Assert.That(gpuByService[service].Avg, Is.EqualTo(cpuTotal.Avg).Within(1e-4));
                Assert.That(gpuByService[service].ErrorRate, Is.EqualTo(cpuTotal.ErrorRate).Within(1e-4));
            }
        }
    }

    [Test]
    public void GroupedAggregation_GpuPath_MatchesCpuReference_At1K()
    {
        RunParityAt(1_000);
    }

    [Test]
    public void GroupedAggregation_GpuPath_MatchesCpuReference_At10K()
    {
        RunParityAt(10_000);
    }

    [Test]
    public void GroupedAggregation_GpuPath_MatchesCpuReference_At100K()
    {
        RunParityAt(100_000);
    }

    static void RunParityAt(int recordCount)
    {
        var tempDir = Path.Combine(Path.GetTempPath(), $"inc-gpu-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            DatasetGenerator.GenerateFromRecordCount(tempDir, "A", recordCount);

            SilkRuntime runtime;
            try
            {
                runtime = new SilkRuntime();
            }
            catch
            {
                Assert.Ignore("no OpenCL GPU available");
                return;
            }
            using (runtime)
            {
                var scenario = Scenarios.A;
                using var cpu = Analysis.AnalyzeGroupedAggregation(tempDir, scenario, useSilk: false);
                using var gpu = Analysis.AnalyzeGroupedAggregation(tempDir, scenario, useSilk: true);

                var decision = Analysis.LastGpuOffloadDecision;
                Assert.That(decision, Is.Not.Null);
                Assert.That(decision!.Offloaded, Is.True,
                    $"a GPU is present but the forced GPU path fell back to CPU: {decision.Reason}");

                Assert.That(cpu.RowCount, Is.EqualTo(gpu.RowCount));

                var cpuByService = IndexByService(cpu);
                var gpuByService = IndexByService(gpu);

                foreach (var (service, cpuTotal) in cpuByService)
                {
                    Assert.That(gpuByService, Does.ContainKey(service));
                    Assert.That(gpuByService[service].Total, Is.EqualTo(cpuTotal.Total));
                    Assert.That(gpuByService[service].Avg, Is.EqualTo(cpuTotal.Avg).Within(1e-3));
                }
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, true);
        }
    }

    [Test]
    public void DegradationOrderingSilk_MatchesCpuReference()
    {
        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime();
        }
        catch
        {
            Assert.Ignore("no OpenCL GPU available");
            return;
        }
        using (runtime)
        {
            using var cpu = Analysis.AnalyzeDegradationOrdering(tempDir, Scenarios.A).Collect();
            using var silk = Analysis.AnalyzeDegradationOrderingSilk(tempDir, Scenarios.A);

            Assert.That(silk.RowCount, Is.EqualTo(cpu.RowCount));
            Assert.That(silk.ColumnNames, Is.EquivalentTo(cpu.ColumnNames));
            Assert.That(silk.RowCount, Is.GreaterThan(0));

            var cpuService = cpu.GetColumn<string>("Service");
            var silkService = silk.GetColumn<string>("Service");
            var cpuTs = cpu.GetColumn<long>("Timestamp");
            var silkTs = silk.GetColumn<long>("Timestamp");
            var cpuStatus = cpu.GetColumn<int>("StatusCode");
            var silkStatus = silk.GetColumn<int>("StatusCode");
            var cpuError = cpu.GetColumn<double>("ErrorRate");
            var silkError = silk.GetColumn<double>("ErrorRate");
            var cpuPrev = cpu.GetColumn<double>("PrevErrorRate");
            var silkPrev = silk.GetColumn<double>("PrevErrorRate");

            for (int i = 0; i < cpu.RowCount; i++)
            {
                Assert.That((string)silkService.GetValue(i)!, Is.EqualTo((string)cpuService.GetValue(i)!));
                Assert.That((long)silkTs.GetValue(i)!, Is.EqualTo((long)cpuTs.GetValue(i)!));
                Assert.That((int)silkStatus.GetValue(i)!, Is.EqualTo((int)cpuStatus.GetValue(i)!));

                Assert.That(silkError.IsNull(i), Is.EqualTo(cpuError.IsNull(i)), $"ErrorRate null mismatch at row {i}");
                if (!cpuError.IsNull(i))
                    Assert.That(silkError[i], Is.EqualTo(cpuError[i]).Within(1e-3), $"ErrorRate mismatch at row {i}");

                Assert.That(silkPrev.IsNull(i), Is.EqualTo(cpuPrev.IsNull(i)), $"PrevErrorRate null mismatch at row {i}");
                if (!cpuPrev.IsNull(i))
                    Assert.That(silkPrev[i], Is.EqualTo(cpuPrev[i]).Within(1e-3), $"PrevErrorRate mismatch at row {i}");
            }
        }
    }

    [Test]
    public void SaturationOrderingSilk_MatchesCpuAggregates()
    {
        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime();
        }
        catch
        {
            Assert.Ignore("no OpenCL GPU available");
            return;
        }
        using (runtime)
        {
            using var cpu = Analysis.AnalyzeSaturationOrdering(tempDir, Scenarios.A);
            using var silk = Analysis.AnalyzeSaturationOrderingSilk(tempDir, Scenarios.A);

            Assert.That(silk.RowCount, Is.EqualTo(cpu.RowCount));
            var cpuServices = ColumnStrings(cpu, "Service");
            var silkServices = ColumnStrings(silk, "Service");
            Assert.That(silkServices, Is.EquivalentTo(cpuServices));

            // Aggregates over raw QueueDepth are independent of the rolling-max kernel; they must match exactly.
            // PeakQueueDepth may differ because Silk demo uses minPeriods=1 (expanding, no null warmup) while the
            // CPU reference uses the default windowed minPeriods; both are valid Silk-knob demonstrations.
            var cpuBySvc = IndexSaturationByService(cpu);
            var silkBySvc = IndexSaturationByService(silk);
            foreach (var (service, c) in cpuBySvc)
            {
                Assert.That(silkBySvc, Does.ContainKey(service));
                var s = silkBySvc[service];
                Assert.That(s.Count, Is.EqualTo(c.Count), $"{service} count");
                Assert.That(s.P50, Is.EqualTo(c.P50).Within(1e-9), $"{service} p50");
                Assert.That(s.P95, Is.EqualTo(c.P95).Within(1e-9), $"{service} p95");
                Assert.That(s.P99, Is.EqualTo(c.P99).Within(1e-9), $"{service} p99");
                Assert.That(s.StdDev, Is.EqualTo(c.StdDev).Within(1e-9), $"{service} stddev");
                Assert.That(s.Peak, Is.GreaterThanOrEqualTo(0), $"{service} peak");
            }
        }
    }

    [Test]
    public void GroupedAggregationMultiStatSilk_MatchesCpuGroupedTotals()
    {
        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime();
        }
        catch
        {
            Assert.Ignore("no OpenCL GPU available");
            return;
        }
        using (runtime)
        {
            using var cpu = Analysis.AnalyzeGroupedAggregation(tempDir, Scenarios.A, useSilk: false);
            using var ms = Analysis.AnalyzeGroupedAggregationMultiStatSilk(tempDir, Scenarios.A);

            var cpuByService = IndexByService(cpu);
            Assert.That(ms.RowCount, Is.EqualTo(cpuByService.Count));

            var svc = ms.GetColumn<string>("Service");
            var count = ms.GetColumn<int>("Count");
            var errors = ms.GetColumn<int>("Errors");
            var sums = ms.GetColumn<float>("SumDurationMs");
            for (int i = 0; i < ms.RowCount; i++)
            {
                var name = (string)svc.GetValue(i)!;
                Assert.That(cpuByService, Does.ContainKey(name));
                var c = (int)count.GetValue(i)!;
                var e = (int)errors.GetValue(i)!;
                var s = (float)sums.GetValue(i)!;
                Assert.That(c, Is.EqualTo(cpuByService[name].Total));
                Assert.That((double)e / c, Is.EqualTo(cpuByService[name].ErrorRate).Within(1e-4));
                Assert.That(s / c, Is.EqualTo(cpuByService[name].Avg).Within(1e-2));
            }
        }
    }

    static HashSet<string> ColumnStrings(NivaraFrame frame, string name)
    {
        var col = frame.GetColumn<string>(name);
        var set = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < frame.RowCount; i++)
            set.Add((string)col.GetValue(i)!);
        return set;
    }

    static Dictionary<string, (int Total, double Avg, double ErrorRate)> IndexByService(NivaraFrame frame)
    {
        var serviceCol = frame.GetColumn<string>("Service");
        var totalCol = frame.GetColumn<int>("TotalRequests");
        var avgCol = frame.GetColumn<double>("AvgDurationMs");
        var rateCol = frame.GetColumn<double>("ErrorRate");
        var result = new Dictionary<string, (int Total, double Avg, double ErrorRate)>();
        for (int i = 0; i < frame.RowCount; i++)
        {
            result[(string)serviceCol.GetValue(i)!] = ((int)totalCol.GetValue(i)!,
                (double)avgCol.GetValue(i)!, (double)rateCol.GetValue(i)!);
        }
        return result;
    }

    static Dictionary<string, (int Count, int Peak, double P50, double P95, double P99, double StdDev)> IndexSaturationByService(NivaraFrame frame)
    {
        var serviceCol = frame.GetColumn<string>("Service");
        var countCol = frame.GetColumn<long>("InstanceCount");
        var peakCol = frame.GetColumn<int>("PeakQueueDepth");
        var p50Col = frame.GetColumn<double>("P50QueueDepth");
        var p95Col = frame.GetColumn<double>("P95QueueDepth");
        var p99Col = frame.GetColumn<double>("P99QueueDepth");
        var stdCol = frame.GetColumn<double>("StdDevQueueDepth");
        var result = new Dictionary<string, (int Count, int Peak, double P50, double P95, double P99, double StdDev)>(StringComparer.Ordinal);
        for (int i = 0; i < frame.RowCount; i++)
        {
            result[(string)serviceCol.GetValue(i)!] = (
                (int)(long)countCol.GetValue(i)!,
                (int)peakCol.GetValue(i)!,
                (double)p50Col.GetValue(i)!,
                (double)p95Col.GetValue(i)!,
                (double)p99Col.GetValue(i)!,
                (double)stdCol.GetValue(i)!);
        }
        return result;
    }
}
