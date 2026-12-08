using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace NivaraFineTuning;

/// <summary>
/// Structured, machine-readable summary emitted by the ft-lora / ft-eval CLI paths.
/// Includes D2a parity status.
/// </summary>
public sealed class LoraSftRunReport
{
    [JsonPropertyName("mode")]
    public string Mode { get; set; } = "";

    [JsonPropertyName("backend")]
    public string Backend { get; set; } = ""; // "cpu" | "silk"

    [JsonPropertyName("precision")]
    public string? Precision { get; set; }

    [JsonPropertyName("quantization")]
    public string? Quantization { get; set; }

    [JsonPropertyName("device")]
    public string Device { get; set; } = "";

    [JsonPropertyName("model")]
    public string Model { get; set; } = "";

    [JsonPropertyName("template")]
    public string Template { get; set; } = "";

    [JsonPropertyName("rank")]
    public int Rank { get; set; }

    [JsonPropertyName("alpha")]
    public float Alpha { get; set; }

    [JsonPropertyName("targets")]
    public string Targets { get; set; } = "";

    [JsonPropertyName("maxLen")]
    public int MaxLen { get; set; }

    [JsonPropertyName("maxExamples")]
    public int MaxExamples { get; set; }

    [JsonPropertyName("seed")]
    public int Seed { get; set; }

    [JsonPropertyName("trainExamples")]
    public int TrainExamples { get; set; }

    [JsonPropertyName("valExamples")]
    public int ValExamples { get; set; }

    [JsonPropertyName("baseParams")]
    public int BaseParams { get; set; }

    [JsonPropertyName("adapterParams")]
    public int AdapterParams { get; set; }

    [JsonPropertyName("trainableParams")]
    public int TrainableParams { get; set; }

    [JsonPropertyName("totalParams")]
    public int TotalParams { get; set; }

    [JsonPropertyName("initialValLoss")]
    public float InitialValLoss { get; set; }

    [JsonPropertyName("bestValLoss")]
    public float BestValLoss { get; set; }

    [JsonPropertyName("bestEpoch")]
    public int BestEpoch { get; set; }

    [JsonPropertyName("elapsedMs")]
    public long ElapsedMs { get; set; }

    [JsonPropertyName("adapterPath")]
    public string? AdapterPath { get; set; }

    [JsonPropertyName("adapterFormat")]
    public string? AdapterFormat { get; set; }

    [JsonPropertyName("adapterSha256")]
    public string? AdapterSha256 { get; set; }

    [JsonPropertyName("parityStatus")]
    public string ParityStatus { get; set; } = "CPU/Silk parity confirmed by controlled synthetic GPU-gated tests.";

    /// <summary>
    /// Requested advisory memory budget in bytes, echoed from <c>--max-memory</c>.
    /// This is not a measured runtime footprint and not a hard runtime cap.
    /// </summary>
    [JsonPropertyName("memoryBudgetBytes")]
    public long? MemoryBudgetBytes { get; set; }

    /// <summary>
    /// Memory budget reporting mode: <c>advisory</c> when a budget was requested, otherwise <c>unspecified</c>.
    /// The report does not include measured peak/actual memory footprint.
    /// </summary>
    [JsonPropertyName("memoryBudgetMode")]
    public string MemoryBudgetMode { get; set; } = "unspecified"; // "advisory" | "unspecified"

    [JsonPropertyName("lossCurve")]
    public List<LoraSftEpochLoss> LossCurve { get; set; } = [];

    [JsonPropertyName("evalRan")]
    public bool EvalRan { get; set; }

    [JsonPropertyName("evalSplit")]
    public string? EvalSplit { get; set; }

    [JsonPropertyName("evalExamples")]
    public int EvalExamples { get; set; }

    [JsonPropertyName("baseMetrics")]
    public string? BaseMetrics { get; set; }

    [JsonPropertyName("adaptedMetrics")]
    public string? AdaptedMetrics { get; set; }

    [JsonPropertyName("evalDeltas")]
    public string? EvalDeltas { get; set; }

    [JsonPropertyName("baseWorklogMetrics")]
    public WorklogEvalMetrics? BaseWorklogMetrics { get; set; }

    [JsonPropertyName("adaptedWorklogMetrics")]
    public WorklogEvalMetrics? AdaptedWorklogMetrics { get; set; }

    [JsonPropertyName("evalElapsedMs")]
    public long EvalElapsedMs { get; set; }

    [JsonPropertyName("datasetPath")]
    public string? DatasetPath { get; set; }

    [JsonPropertyName("datasetName")]
    public string? DatasetName { get; set; }

    [JsonPropertyName("datasetProvenanceHash")]
    public string? DatasetProvenanceHash { get; set; }

    [JsonPropertyName("decodeMode")]
    public string? DecodeMode { get; set; }

    [JsonPropertyName("evalMaxNewTokens")]
    public int? EvalMaxNewTokens { get; set; }

    [JsonPropertyName("timestampUtc")]
    public string? TimestampUtc { get; set; }

    [JsonPropertyName("commandLine")]
    public string? CommandLine { get; set; }

    public static JsonSerializerOptions SerializerOptions { get; } = new() { WriteIndented = true };

    public void Save(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(this, SerializerOptions));
    }

    public void SaveMarkdown(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(path, ToMarkdown());
    }

    public string ToMarkdown()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"# LoRA SFT Run Report");
        sb.AppendLine();
        sb.AppendLine("## Summary");
        sb.AppendLine();
        var baseHeadline = FormatCaseSuccessHeadline("Tool-call/behavior success (base)", BaseWorklogMetrics);
        var adaptedHeadline = FormatCaseSuccessHeadline("Tool-call/behavior success (adapted)", AdaptedWorklogMetrics);
        var deltaHeadline = FormatCaseSuccessDelta(BaseWorklogMetrics, AdaptedWorklogMetrics);
        if (baseHeadline is not null) sb.AppendLine($"- **{baseHeadline}**");
        if (adaptedHeadline is not null) sb.AppendLine($"- **{adaptedHeadline}**");
        if (deltaHeadline is not null) sb.AppendLine($"- **{deltaHeadline}**");
        if (baseHeadline is null && adaptedHeadline is null)
            sb.AppendLine("- No eval case-success metrics recorded.");
        sb.AppendLine();
        sb.AppendLine($"- **Mode:** {Mode}");
        sb.AppendLine($"- **Backend:** {Backend}");
        sb.AppendLine($"- **Precision:** {Precision ?? "(unspecified)"}");
        sb.AppendLine($"- **Quantization:** {Quantization ?? "(unspecified)"}");
        sb.AppendLine($"- **Device:** {Device}");
        sb.AppendLine($"- **Model:** {Model}");
        sb.AppendLine($"- **Template:** {Template}");
        sb.AppendLine($"- **Rank:** {Rank}");
        sb.AppendLine($"- **Alpha:** {Alpha}");
        sb.AppendLine($"- **Targets:** {Targets}");
        sb.AppendLine($"- **MaxLen:** {MaxLen}");
        sb.AppendLine($"- **MaxExamples:** {MaxExamples}");
        sb.AppendLine($"- **Seed:** {Seed}");
        sb.AppendLine($"- **Train examples:** {TrainExamples}");
        sb.AppendLine($"- **Val examples:** {ValExamples}");
        sb.AppendLine();
        sb.AppendLine("## Provenance");
        sb.AppendLine();
        sb.AppendLine($"- **Dataset path:** {DatasetPath ?? "(none)"}");
        sb.AppendLine($"- **Dataset name:** {DatasetName ?? "(none)"}");
        sb.AppendLine($"- **Dataset provenance hash:** {DatasetProvenanceHash ?? "(none)"}");
        sb.AppendLine($"- **Decode mode:** {DecodeMode ?? "(none)"}");
        sb.AppendLine($"- **Eval max new tokens:** {(EvalMaxNewTokens.HasValue ? EvalMaxNewTokens.Value.ToString() : "(none)")}");
        sb.AppendLine($"- **Timestamp (UTC):** {TimestampUtc ?? "(none)"}");
        sb.AppendLine($"- **Command:** {(string.IsNullOrWhiteSpace(CommandLine) ? "(none)" : CommandLine)}");
        sb.AppendLine();
        sb.AppendLine("## Parameters");
        sb.AppendLine();
        sb.AppendLine($"- **Base params:** {BaseParams:N0}");
        sb.AppendLine($"- **Adapter params:** {AdapterParams:N0}");
        sb.AppendLine($"- **Trainable params:** {TrainableParams:N0}");
        sb.AppendLine($"- **Total params:** {TotalParams:N0}");
        sb.AppendLine();
        sb.AppendLine("## Training");
        sb.AppendLine();
        sb.AppendLine($"- **Initial val loss:** {InitialValLoss:F4}");
        sb.AppendLine($"- **Best val loss:** {BestValLoss:F4}");
        sb.AppendLine($"- **Best epoch:** {BestEpoch}");
        sb.AppendLine($"- **Elapsed (ms):** {ElapsedMs}");
        if (LossCurve.Count > 0)
        {
            sb.AppendLine();
            sb.AppendLine("### Loss curve");
            sb.AppendLine();
            sb.AppendLine("| Epoch | Train loss | Val loss |");
            sb.AppendLine("|---|---:|---:|");
            foreach (var e in LossCurve)
                sb.AppendLine($"| {e.Epoch} | {(e.TrainLoss.HasValue ? e.TrainLoss.Value.ToString("F4") : "n/a")} | {e.ValLoss:F4} |");
        }
        sb.AppendLine();
        sb.AppendLine("## Memory budget (advisory, requested only)");
        sb.AppendLine();
        sb.AppendLine($"- **Requested advisory budget (bytes):** {(MemoryBudgetBytes.HasValue ? MemoryBudgetBytes.Value.ToString("N0") : "unspecified")}");
        sb.AppendLine($"- **Mode:** {MemoryBudgetMode} (requested budget only; not measured runtime footprint; not a hard runtime cap)");
        sb.AppendLine();
        sb.AppendLine("## Adapter");
        sb.AppendLine();
        sb.AppendLine($"- **Path:** {AdapterPath ?? "(none)"}");
        sb.AppendLine($"- **Format:** {AdapterFormat ?? "(none)"}");
        sb.AppendLine($"- **SHA256:** {AdapterSha256 ?? "(none)"}");
        sb.AppendLine();
        sb.AppendLine("## Eval");
        sb.AppendLine();
        sb.AppendLine($"- **Eval ran:** {EvalRan}");
        if (EvalRan)
        {
            sb.AppendLine($"- **Split:** {EvalSplit}");
            sb.AppendLine($"- **Examples:** {EvalExamples}");
            if (EvalElapsedMs > 0)
                sb.AppendLine($"- **Eval elapsed (ms):** {EvalElapsedMs}");
        }
        if (!string.IsNullOrWhiteSpace(BaseMetrics))
        {
            sb.AppendLine();
            sb.AppendLine("### Base metrics");
            sb.AppendLine();
            sb.AppendLine("```");
            sb.AppendLine(BaseMetrics);
            sb.AppendLine("```");
        }
        if (!string.IsNullOrWhiteSpace(AdaptedMetrics))
        {
            sb.AppendLine();
            sb.AppendLine("### Adapted metrics");
            sb.AppendLine();
            sb.AppendLine("```");
            sb.AppendLine(AdaptedMetrics);
            sb.AppendLine("```");
        }
        if (!string.IsNullOrWhiteSpace(EvalDeltas))
        {
            sb.AppendLine();
            sb.AppendLine("### Deltas");
            sb.AppendLine();
            sb.AppendLine("```");
            sb.AppendLine(EvalDeltas);
            sb.AppendLine("```");
        }
        sb.AppendLine();
        sb.AppendLine("## Parity status");
        sb.AppendLine();
        sb.AppendLine(ParityStatus);
        return sb.ToString();
    }

    public static string? Sha256File(string? path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return null;
        using var sha = SHA256.Create();
        using var stream = File.OpenRead(path);
        return Convert.ToHexString(sha.ComputeHash(stream)).ToLowerInvariant();
    }

    public static string? TryReadDatasetProvenanceHash(string? datasetPath)
    {
        if (string.IsNullOrWhiteSpace(datasetPath)) return null;

        try
        {
            string? dir = File.Exists(datasetPath)
                ? Path.GetDirectoryName(Path.GetFullPath(datasetPath))
                : (Directory.Exists(datasetPath) ? Path.GetFullPath(datasetPath) : Path.GetDirectoryName(Path.GetFullPath(datasetPath)));
            if (string.IsNullOrWhiteSpace(dir)) return null;

            var provenancePath = Path.Combine(dir, "provenance.json");
            if (!File.Exists(provenancePath)) return null;

            using var doc = JsonDocument.Parse(File.ReadAllText(provenancePath));
            if (doc.RootElement.TryGetProperty("provenanceHash", out var hashProp) && hashProp.ValueKind == JsonValueKind.String)
            {
                var value = hashProp.GetString();
                return string.IsNullOrWhiteSpace(value) ? null : value;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or NotSupportedException)
        {
            return null;
        }

        return null;
    }

    public static string? FormatCaseSuccessHeadline(string label, WorklogEvalMetrics? metrics)
    {
        if (metrics is null) return null;
        return string.Create(CultureInfo.InvariantCulture, $"{label}: {metrics.CaseSuccessCorrect}/{metrics.CaseSuccessTotal} ({metrics.CaseSuccessRate * 100:0.0}%)");
    }

    public static string? FormatCaseSuccessDelta(WorklogEvalMetrics? baseMetrics, WorklogEvalMetrics? adaptedMetrics)
    {
        if (baseMetrics is null || adaptedMetrics is null) return null;
        double deltaPp = (adaptedMetrics.CaseSuccessRate - baseMetrics.CaseSuccessRate) * 100.0;
        string sign = deltaPp > 0 ? "+" : "";
        return string.Create(CultureInfo.InvariantCulture, $"Delta: {sign}{deltaPp:0.0} pp ({baseMetrics.CaseSuccessRate * 100:0.0}% -> {adaptedMetrics.CaseSuccessRate * 100:0.0}%)");
    }
}

public sealed record LoraSftEpochLoss(int Epoch, float? TrainLoss, float ValLoss);
