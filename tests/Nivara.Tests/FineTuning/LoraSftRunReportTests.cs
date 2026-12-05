using NivaraFineTuning;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.FineTuning;

[TestFixture]
public sealed class LoraSftRunReportTests
{
    [Test]
    public void Save_RoundTripsAllFields()
    {
        var report = new LoraSftRunReport
        {
            Mode = "ft-lora",
            Backend = "cpu",
            Device = "cpu",
            Model = "qwen2.5-0.5b-instruct",
            Template = "qwen",
            Rank = 8,
            Alpha = 16f,
            Targets = "q,v",
            MaxLen = 256,
            MaxExamples = 32,
            Seed = 42,
            TrainExamples = 24,
            ValExamples = 8,
            BaseParams = 1000,
            AdapterParams = 200,
            TrainableParams = 200,
            TotalParams = 1200,
            InitialValLoss = 2.5f,
            BestValLoss = 2.0f,
            BestEpoch = 1,
            ElapsedMs = 1234,
            AdapterPath = "out/lora_adapters.json",
            AdapterFormat = "nivara-lora-sft-adapters-v1",
            AdapterSha256 = "abc123",
            MemoryBudgetBytes = 1073741824,
            MemoryBudgetMode = "advisory",
            EvalRan = true,
            EvalSplit = "val",
            EvalExamples = 8,
            BaseMetrics = "Base\ntotal=8",
            AdaptedMetrics = "LoRA-adapted\ntotal=8",
            EvalDeltas = "ticket: +10.0%",
            BaseWorklogMetrics = new WorklogEvalMetrics(8, 6, 5, 5, 5, 1, 2, 1, 1, 1, 1),
            AdaptedWorklogMetrics = new WorklogEvalMetrics(8, 8, 7, 7, 7, 2, 2, 1, 1, 1, 1),
            EvalElapsedMs = 456,
            DatasetPath = "samples/data/worklog/test.jsonl",
            DatasetName = "test.jsonl",
            DatasetProvenanceHash = "deadbeef",
            DecodeMode = "greedy",
            EvalMaxNewTokens = 128,
            TimestampUtc = "2026-12-05T12:00:00Z",
            CommandLine = "NivaraFineTuning --mode ft-eval --template qwen",
            LossCurve =
            {
                new LoraSftEpochLoss(1, 2.4f, 2.1f),
            },
        };

        var path = Path.Combine(Path.GetTempPath(), "lora-report-test.json");
        report.Save(path);
        var json = File.ReadAllText(path);
        var loaded = JsonSerializer.Deserialize<LoraSftRunReport>(json, LoraSftRunReport.SerializerOptions);

        Assert.That(loaded, Is.Not.Null);
        Assert.That(loaded!.Mode, Is.EqualTo("ft-lora"));
        Assert.That(loaded.Backend, Is.EqualTo("cpu"));
        Assert.That(loaded.BaseParams, Is.EqualTo(1000));
        Assert.That(loaded.AdapterParams, Is.EqualTo(200));
        Assert.That(loaded.TrainableParams, Is.EqualTo(200));
        Assert.That(loaded.TotalParams, Is.EqualTo(1200));
        Assert.That(loaded.MemoryBudgetBytes, Is.EqualTo(1073741824));
        Assert.That(loaded.MemoryBudgetMode, Is.EqualTo("advisory"));
        Assert.That(loaded.EvalRan, Is.True);
        Assert.That(loaded.EvalExamples, Is.EqualTo(8));
        Assert.That(loaded.LossCurve, Has.Count.EqualTo(1));
        Assert.That(loaded.LossCurve[0].TrainLoss, Is.EqualTo(2.4f));
        Assert.That(loaded.LossCurve[0].ValLoss, Is.EqualTo(2.1f));
        Assert.That(loaded.EvalDeltas, Does.Contain("ticket"));
        Assert.That(loaded.BaseWorklogMetrics, Is.Not.Null);
        Assert.That(loaded.BaseWorklogMetrics!.Total, Is.EqualTo(8));
        Assert.That(loaded.BaseWorklogMetrics.ValidStructure, Is.EqualTo(6));
        Assert.That(loaded.AdaptedWorklogMetrics, Is.Not.Null);
        Assert.That(loaded.AdaptedWorklogMetrics!.TicketCorrect, Is.EqualTo(7));
        Assert.That(loaded.EvalElapsedMs, Is.EqualTo(456));
        Assert.That(loaded.DatasetPath, Is.EqualTo("samples/data/worklog/test.jsonl"));
        Assert.That(loaded.DatasetName, Is.EqualTo("test.jsonl"));
        Assert.That(loaded.DatasetProvenanceHash, Is.EqualTo("deadbeef"));
        Assert.That(loaded.DecodeMode, Is.EqualTo("greedy"));
        Assert.That(loaded.EvalMaxNewTokens, Is.EqualTo(128));
        Assert.That(loaded.TimestampUtc, Is.EqualTo("2026-12-05T12:00:00Z"));
        Assert.That(loaded.CommandLine, Does.Contain("ft-eval"));

        File.Delete(path);
    }

    [Test]
    public void Save_OldJsonWithoutProvenanceFields_DeserializesWithNulls()
    {
        const string oldJson = """
        {
          "mode": "ft-eval",
          "backend": "cpu",
          "model": "smollm",
          "evalRan": true,
          "evalExamples": 4
        }
        """;

        var loaded = JsonSerializer.Deserialize<LoraSftRunReport>(oldJson, LoraSftRunReport.SerializerOptions);

        Assert.That(loaded, Is.Not.Null);
        Assert.That(loaded!.Mode, Is.EqualTo("ft-eval"));
        Assert.That(loaded.EvalExamples, Is.EqualTo(4));
        Assert.That(loaded.DatasetPath, Is.Null);
        Assert.That(loaded.DatasetProvenanceHash, Is.Null);
        Assert.That(loaded.DecodeMode, Is.Null);
        Assert.That(loaded.EvalMaxNewTokens, Is.Null);
        Assert.That(loaded.TimestampUtc, Is.Null);
        Assert.That(loaded.CommandLine, Is.Null);
    }

    [Test]
    public void SaveMarkdown_ContainsKeySections()
    {
        var report = new LoraSftRunReport
        {
            Mode = "ft-eval",
            Backend = "cpu",
            Device = "cpu",
            Model = "smollm",
            Template = "smollm",
            Rank = 4,
            Alpha = 8f,
            Targets = "q,v",
            MaxLen = 128,
            MaxExamples = 8,
            Seed = 7,
            TrainExamples = 0,
            ValExamples = 4,
            BaseParams = 500,
            AdapterParams = 50,
            TrainableParams = 50,
            TotalParams = 550,
            InitialValLoss = 3f,
            BestValLoss = 2.8f,
            BestEpoch = 1,
            ElapsedMs = 100,
            MemoryBudgetBytes = null,
            MemoryBudgetMode = "unspecified",
            EvalRan = true,
            EvalSplit = "test",
            EvalExamples = 4,
            BaseMetrics = "Base\ntotal=4",
            AdaptedMetrics = "LoRA-adapted\ntotal=4",
        };

        var path = Path.Combine(Path.GetTempPath(), "lora-report-test.md");
        report.SaveMarkdown(path);
        var md = File.ReadAllText(path);

        Assert.That(md, Does.Contain("# LoRA SFT Run Report"));
        Assert.That(md, Does.Contain("## Parameters"));
        Assert.That(md, Does.Contain("Base params:"));
        Assert.That(md, Does.Contain("Adapter params:"));
        Assert.That(md, Does.Contain("## Memory budget (advisory, requested only)"));
        Assert.That(md, Does.Contain("Requested advisory budget (bytes):"));
        Assert.That(md, Does.Contain("requested budget only; not measured runtime footprint; not a hard runtime cap"));
        Assert.That(md, Does.Contain("unspecified"));
        Assert.That(md, Does.Contain("## Eval"));
        Assert.That(md, Does.Contain("## Parity status"));
        Assert.That(md, Does.Contain("CPU/Silk parity confirmed"));

        File.Delete(path);
    }

    [Test]
    public void Sha256File_MissingPath_ReturnsNull()
    {
        Assert.That(LoraSftRunReport.Sha256File(null), Is.Null);
        Assert.That(LoraSftRunReport.Sha256File("does-not-exist.json"), Is.Null);
    }

    [Test]
    public void Save_SilkFtEvalReport_RoundTripsBackendDeviceAndMetrics()
    {
        var report = new LoraSftRunReport
        {
            Mode = "ft-eval",
            Backend = "silk",
            Device = "Intel(R) Graphics",
            Model = "qwen2.5-0.5b-instruct",
            Template = "qwen",
            Rank = 4,
            Alpha = 8f,
            Targets = "q,v",
            MaxLen = 128,
            MaxExamples = 4,
            Seed = 42,
            TrainExamples = 0,
            ValExamples = 4,
            EvalRan = true,
            EvalSplit = "test",
            EvalExamples = 4,
            BaseMetrics = "Base\ntotal=4",
            AdaptedMetrics = "LoRA-adapted\ntotal=4",
            EvalDeltas = "ticket: +25.0%",
            BaseWorklogMetrics = new WorklogEvalMetrics(4, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0),
            AdaptedWorklogMetrics = new WorklogEvalMetrics(4, 4, 3, 3, 3, 0, 0, 0, 0, 0, 0),
            AdapterPath = "out/lora-adapter.json",
            AdapterFormat = "nivara-lora-sft-adapters-v1",
            AdapterSha256 = "deadbeef",
        };

        var path = Path.Combine(Path.GetTempPath(), $"lora-silk-eval-{Guid.NewGuid():N}.json");
        try
        {
            report.Save(path);
            var loaded = JsonSerializer.Deserialize<LoraSftRunReport>(File.ReadAllText(path), LoraSftRunReport.SerializerOptions);

            Assert.That(loaded, Is.Not.Null);
            Assert.That(loaded!.Mode, Is.EqualTo("ft-eval"));
            Assert.That(loaded.Backend, Is.EqualTo("silk"));
            Assert.That(loaded.Device, Is.EqualTo("Intel(R) Graphics"));
            Assert.That(loaded.EvalRan, Is.True);
            Assert.That(loaded.EvalSplit, Is.EqualTo("test"));
            Assert.That(loaded.BaseWorklogMetrics, Is.Not.Null);
            Assert.That(loaded.AdaptedWorklogMetrics, Is.Not.Null);
            Assert.That(loaded.EvalDeltas, Does.Contain("ticket"));
            Assert.That(loaded.AdapterFormat, Is.EqualTo("nivara-lora-sft-adapters-v1"));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void SaveMarkdown_SilkFtEvalReport_ContainsBackendDeviceAndEval()
    {
        var report = new LoraSftRunReport
        {
            Mode = "ft-eval",
            Backend = "silk",
            Device = "Intel(R) Graphics",
            Model = "qwen2.5-0.5b-instruct",
            Template = "qwen",
            EvalRan = true,
            EvalSplit = "test",
            EvalExamples = 4,
            BaseMetrics = "Base\ntotal=4",
            AdaptedMetrics = "LoRA-adapted\ntotal=4",
        };

        var md = report.ToMarkdown();

        Assert.That(md, Does.Contain("**Backend:** silk"));
        Assert.That(md, Does.Contain("**Device:** Intel(R) Graphics"));
        Assert.That(md, Does.Contain("## Eval"));
        Assert.That(md, Does.Contain("Base metrics"));
        Assert.That(md, Does.Contain("Adapted metrics"));
    }

    [Test]
    public void Save_SilkFtLoraEvalReport_RoundTripsEvalFields()
    {
        var report = new LoraSftRunReport
        {
            Mode = "ft-lora",
            Backend = "silk",
            Device = "Intel(R) OpenCL GPU",
            Model = "qwen2.5-0.5b-instruct",
            Template = "qwen",
            Rank = 8,
            Alpha = 16f,
            Targets = "q,v",
            MaxLen = 256,
            MaxExamples = 32,
            Seed = 42,
            TrainExamples = 24,
            ValExamples = 8,
            BaseParams = 1000,
            AdapterParams = 200,
            TrainableParams = 200,
            TotalParams = 1200,
            InitialValLoss = 2.5f,
            BestValLoss = 2.0f,
            BestEpoch = 1,
            ElapsedMs = 1234,
            AdapterPath = "out/lora-adapter.json",
            AdapterFormat = "nivara-lora-sft-adapters-v1",
            AdapterSha256 = "abc123",
            MemoryBudgetBytes = 1073741824,
            MemoryBudgetMode = "advisory",
            EvalRan = true,
            EvalSplit = "val",
            EvalExamples = 8,
            BaseMetrics = "Base\n  total=8",
            AdaptedMetrics = "LoRA-adapted\n  total=8",
            EvalDeltas = "valid_structure: +25.0%\nticket:          +25.0%",
            BaseWorklogMetrics = new WorklogEvalMetrics(8, 6, 5, 5, 5, 1, 2, 1, 1, 1, 1),
            AdaptedWorklogMetrics = new WorklogEvalMetrics(8, 8, 7, 7, 7, 2, 2, 1, 1, 1, 1),
            EvalElapsedMs = 456,
        };

        var path = Path.Combine(Path.GetTempPath(), $"silk-ft-lora-eval-report-{Guid.NewGuid():N}.json");
        try
        {
            report.Save(path);
            var loaded = JsonSerializer.Deserialize<LoraSftRunReport>(File.ReadAllText(path), LoraSftRunReport.SerializerOptions);
            Assert.That(loaded, Is.Not.Null);
            Assert.That(loaded!.Mode, Is.EqualTo("ft-lora"));
            Assert.That(loaded.Backend, Is.EqualTo("silk"));
            Assert.That(loaded.Device, Is.EqualTo("Intel(R) OpenCL GPU"));
            Assert.That(loaded.EvalRan, Is.True);
            Assert.That(loaded.EvalSplit, Is.EqualTo("val"));
            Assert.That(loaded.EvalExamples, Is.EqualTo(8));
            Assert.That(loaded.BaseWorklogMetrics, Is.Not.Null);
            Assert.That(loaded.AdaptedWorklogMetrics, Is.Not.Null);
            Assert.That(loaded.BaseWorklogMetrics!.Total, Is.EqualTo(8));
            Assert.That(loaded.AdaptedWorklogMetrics!.Total, Is.EqualTo(8));
            Assert.That(loaded.EvalDeltas, Does.Contain("valid_structure"));
            Assert.That(loaded.EvalElapsedMs, Is.EqualTo(456));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void SaveMarkdown_SilkFtLoraEvalReport_ContainsEvalSections()
    {
        var report = new LoraSftRunReport
        {
            Mode = "ft-lora",
            Backend = "silk",
            Device = "Intel(R) OpenCL GPU",
            Model = "qwen2.5-0.5b-instruct",
            Template = "qwen",
            EvalRan = true,
            EvalSplit = "val",
            EvalExamples = 8,
            EvalElapsedMs = 456,
            BaseMetrics = "Base\n  total=8",
            AdaptedMetrics = "LoRA-adapted\n  total=8",
            EvalDeltas = "valid_structure: +25.0%\nticket:          +25.0%",
        };

        var path = Path.Combine(Path.GetTempPath(), $"silk-ft-lora-eval-report-{Guid.NewGuid():N}.md");
        try
        {
            report.SaveMarkdown(path);
            var md = File.ReadAllText(path);
            Assert.That(md, Does.Contain("- **Backend:** silk"));
            Assert.That(md, Does.Contain("- **Eval ran:** True"));
            Assert.That(md, Does.Contain("- **Split:** val"));
            Assert.That(md, Does.Contain("### Base metrics"));
            Assert.That(md, Does.Contain("### Adapted metrics"));
            Assert.That(md, Does.Contain("### Deltas"));
            Assert.That(md, Does.Contain("valid_structure: +25.0%"));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void SaveMarkdown_IncludesSummaryAndProvenanceFields()
    {
        var report = new LoraSftRunReport
        {
            Mode = "ft-eval",
            Backend = "cpu",
            Device = "cpu",
            Model = "qwen2.5-0.5b-instruct",
            Template = "qwen",
            EvalRan = true,
            EvalSplit = "test",
            EvalExamples = 10,
            BaseWorklogMetrics = new WorklogEvalMetrics(10, 4, 3, 3, 3, 1, 2, 1, 1, 1, 1, 4, 10),
            AdaptedWorklogMetrics = new WorklogEvalMetrics(10, 8, 7, 7, 7, 2, 2, 1, 1, 1, 1, 8, 10),
            DatasetPath = "samples/data/worklog/test.jsonl",
            DatasetName = "test.jsonl",
            DatasetProvenanceHash = "hash123",
            DecodeMode = "greedy",
            EvalMaxNewTokens = 128,
            TimestampUtc = "2026-12-05T12:00:00Z",
            CommandLine = "NivaraFineTuning --mode ft-eval"
        };

        var md = report.ToMarkdown();

        Assert.That(md, Does.Contain("## Summary"));
        Assert.That(md, Does.Contain("Tool-call/behavior success (base): 4/10 (40.0%)"));
        Assert.That(md, Does.Contain("Tool-call/behavior success (adapted): 8/10 (80.0%)"));
        Assert.That(md, Does.Contain("Delta: +40.0 pp (40.0% -> 80.0%)"));
        Assert.That(md, Does.Contain("## Provenance"));
        Assert.That(md, Does.Contain("Dataset path:** samples/data/worklog/test.jsonl"));
        Assert.That(md, Does.Contain("Dataset provenance hash:** hash123"));
        Assert.That(md, Does.Contain("Decode mode:** greedy"));
        Assert.That(md, Does.Contain("Eval max new tokens:** 128"));
        Assert.That(md, Does.Contain("Timestamp (UTC):** 2026-12-05T12:00:00Z"));
        Assert.That(md, Does.Contain("Command:** NivaraFineTuning --mode ft-eval"));
        Assert.That(md, Does.Contain("## Eval"));
        Assert.That(md, Does.Contain("## Parity status"));
    }

    [Test]
    public void WritePerCaseJsonl_WritesOneRecordPerCaseWithExpectedSuccess()
    {
        var examples = new List<WorklogSftExample>
        {
            new([
                new("system", "s"),
                new("user", "log 2h to ABC-1 on 2026-07-19"),
                new("assistant", "<tool_call><function>LogTime</function><parameter=ticket>ABC-1</parameter><parameter=hours>2</parameter><parameter=date>2026-07-19</parameter></tool_call>")
            ]),
            new([
                new("system", "s"),
                new("user", "log 1h to ABC-2 on 2026-07-19"),
                new("assistant", "<tool_call><function>LogTime</function><parameter=ticket>ABC-2</parameter><parameter=hours>1</parameter><parameter=date>2026-07-19</parameter></tool_call>")
            ])
        };

        static string Predict(WorklogSftExample ex)
        {
            var assistant = ex.Messages.Last(m => m.Role == "assistant").Content;
            return assistant.Contains("ABC-1", StringComparison.Ordinal) ? assistant : "I need clarification.";
        }

        var (metrics, cases) = WorklogSftEvaluator.EvaluateDetailed(examples, Predict);
        var path = Path.Combine(Path.GetTempPath(), $"per-case-{Guid.NewGuid():N}.jsonl");
        try
        {
            WorklogSftEvaluator.WritePerCaseJsonl(path, cases);
            var lines = File.ReadAllLines(path);
            Assert.That(lines, Has.Length.EqualTo(2));

            using var doc0 = JsonDocument.Parse(lines[0]);
            using var doc1 = JsonDocument.Parse(lines[1]);
            Assert.That(doc0.RootElement.GetProperty("index").GetInt32(), Is.EqualTo(0));
            Assert.That(doc0.RootElement.GetProperty("success").GetBoolean(), Is.True);
            Assert.That(doc0.RootElement.GetProperty("caseKind").GetString(), Is.EqualTo("tool_call"));
            Assert.That(doc1.RootElement.GetProperty("index").GetInt32(), Is.EqualTo(1));
            Assert.That(doc1.RootElement.GetProperty("success").GetBoolean(), Is.False);
            Assert.That(doc1.RootElement.GetProperty("reason").GetString(), Is.EqualTo("missing_tool_call"));

            Assert.That(metrics.CaseSuccessCorrect, Is.EqualTo(cases.Count(c => c.Success)));
            Assert.That(metrics.Total, Is.EqualTo(cases.Count));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
